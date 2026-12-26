"""三个本地引擎的封装：语音识别、中日互译、语音合成。

全部离线运行：
  - 识别：faster-whisper（本机 GPU，int8+f16）
  - 翻译：本机 Ollama 上的 Qwen3-4B-Instruct
  - 日语播报：VOICEVOX 引擎（本机 127.0.0.1:50021，CPU）
  - 中文播报：Windows 系统语音（SAPI）
"""
import io
import json
import os
import sqlite3  # noqa: F401  (pywin32 的依赖链需要)
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

SR = 16000

VOICEVOX_URL = "http://127.0.0.1:50021"
OLLAMA_URL = "http://127.0.0.1:11434"

try:
    from opencc import OpenCC

    _T2S = OpenCC("t2s")
except Exception:  # 没装也不影响主流程
    _T2S = None


def to_simplified(text):
    """Whisper 偶尔把普通话识别成繁体，统一转简体，避免影响译文和阅读。"""
    if _T2S is None or not text:
        return text
    try:
        return _T2S.convert(text)
    except Exception:
        return text


# ---------------------------------------------------------------- 工具函数
def wav_bytes_to_float32(raw):
    """把 wav 字节流解成 (float32 单声道数组, 采样率)。"""
    with wave.open(io.BytesIO(raw), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def _post_json(url, payload, timeout=60):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------- 识别
class ASREngine:
    """faster-whisper 封装。GPU 优先，失败自动退回 CPU。"""

    def __init__(self, model_name="medium", log=print):
        from faster_whisper import WhisperModel

        self.log = log
        self.model_name = model_name
        self.device = "cuda"
        self.compute_type = "int8_float16"
        t0 = time.time()
        try:
            self.model = WhisperModel(
                model_name,
                device="cuda",
                compute_type="int8_float16",
                download_root=MODELS,
                cpu_threads=8,
                num_workers=1,
            )
        except Exception as exc:  # 显存不足等情况下退回 CPU
            self.log(f"GPU 加载失败（{exc}），改用 CPU")
            self.device = "cpu"
            self.compute_type = "int8"
            self.model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                download_root=MODELS,
                cpu_threads=8,
                num_workers=1,
            )
        self.lock = threading.Lock()
        self.load_seconds = time.time() - t0
        self.log(f"识别模型 {model_name} 就绪（{self.device}），耗时 {self.load_seconds:.1f}s")
        self._warmup()

    def _warmup(self):
        try:
            silence = np.zeros(SR * 1, dtype=np.float32)
            with self.lock:
                segments, _ = self.model.transcribe(silence, beam_size=1, vad_filter=True)
                list(segments)
            self.log("识别引擎预热完成")
        except Exception as exc:
            self.log(f"预热跳过：{exc}")

    def transcribe(self, audio, language=None):
        """返回 (文本, 检测语言, 置信度)。音频为 16k 单声道 float32。"""
        if audio is None or len(audio) < SR * 0.2:
            return "", None, 0.0
        with self.lock:
            segments, info = self.model.transcribe(
                audio,
                language=language,
                beam_size=1,
                best_of=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            text = "".join(s.text for s in segments).strip()
        if info.language in ("zh", "yue", "wuu", "nan", "hak"):
            text = to_simplified(text)
        return text, info.language, float(info.language_probability)


# ---------------------------------------------------------------- 翻译
class Translator:
    """本机 Ollama 上的 Qwen 系列，做中日互译。"""

    SYS = (
        "你是专业的中日商务同声传译。把用户给的这一句话译成目标语言：\n"
        "1. 只输出译文本身，不要解释、不要引号、不要语言标签、不要换行；\n"
        "2. 忠实对应原句的每个信息点，不要概括、不要改写成「议题是」这类转述；\n"
        "3. 保留原句的说话意图（陈述、请求、确认、提议、否定）；\n"
        "4. 日语用自然得体的商务敬语，中文简洁准确；\n"
        "5. 商务与工业语境下「試験」指测试/试验，不译成考试；「登録」指引注册/登记。"
    )

    def __init__(self, model="qwen3-4b-local:latest", log=print):
        self.model = model
        self.log = log
        self.lock = threading.Lock()
        self._warm()

    def _warm(self):
        try:
            self.translate("你好，测试一下。", "ja")
            self.log(f"翻译模型 {self.model} 预热完成")
        except Exception as exc:
            self.log(f"翻译预热失败：{exc}")

    def available(self):
        try:
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
                data = json.loads(r.read().decode("utf-8"))
            return any(m["name"] == self.model for m in data.get("models", []))
        except Exception:
            return False

    def translate(self, text, target, timeout=30):
        """target: 'ja' 或 'zh'"""
        if not text.strip():
            return ""
        lang_name = "日语" if target == "ja" else "中文"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYS},
                {"role": "user", "content": f"译成{lang_name}：{text}"},
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
                "num_predict": 320,
                "repeat_penalty": 1.05,
            },
            "keep_alive": "30m",
        }
        with self.lock:
            raw = _post_json(f"{OLLAMA_URL}/api/chat", payload, timeout=timeout)
        data = json.loads(raw.decode("utf-8"))
        out = (data.get("message") or {}).get("content", "")
        return clean_translation(out)


def clean_translation(text):
    """去掉模型偶尔带出的包装：引号、语言标签、多余空行。"""
    t = text.strip()
    for _ in range(3):
        changed = False
        for pref in ("译文：", "译文:", "翻译：", "翻译:", "日语：", "日语:", "中文：", "中文:", "日文：", "日文:"):
            if t.startswith(pref):
                t = t[len(pref):].strip()
                changed = True
        for a, b in (("「", "」"), ("“", "”"), ("\"", "\""), ("『", "』"), ("【", "】")):
            if t.startswith(a) and t.endswith(b) and len(t) > len(a) + len(b):
                t = t[len(a):-len(b)].strip()
                changed = True
        if not changed:
            break
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return lines[0] if lines else ""


# ---------------------------------------------------------------- 日语播报
class VoiceVoxTTS:
    """VOICEVOX 本地引擎。默认音色 11 = 玄野武宏（男声，商务感）。"""

    def __init__(self, speaker=11, log=print):
        self.speaker = speaker
        self.log = log
        self.lock = threading.Lock()
        self.ready = self.check()
        if self.ready:
            self.warmup()

    def warmup(self):
        t0 = time.time()
        audio, sr = self.synth("こんにちは、よろしくお願いします。")
        cost = (time.time() - t0) * 1000
        if audio is None:
            self.log("日语播报预热失败")
        else:
            self.log(f"日语播报预热完成（{cost:.0f}ms）")

    def check(self):
        try:
            with urllib.request.urlopen(f"{VOICEVOX_URL}/version", timeout=3) as r:
                ver = r.read().decode("utf-8").strip().strip('"')
            self.log(f"VOICEVOX 引擎在线，版本 {ver}")
            return True
        except Exception as exc:
            self.log(f"VOICEVOX 未就绪：{exc}")
            return False

    def speakers(self):
        try:
            with urllib.request.urlopen(f"{VOICEVOX_URL}/speakers", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            return []
        out = []
        for sp in data:
            for st in sp.get("styles", []):
                out.append({"id": st["id"], "name": f"{sp['name']}（{st['name']}）"})
        return out

    def synth(self, text, timeout=25):
        """返回 (float32 数组, 采样率)；失败返回 (None, 0)。"""
        if not text.strip():
            return None, 0
        q = urllib.parse.urlencode({"text": text, "speaker": self.speaker})
        with self.lock:
            try:
                req = urllib.request.Request(f"{VOICEVOX_URL}/audio_query?{q}", method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    query = json.loads(r.read().decode("utf-8"))
                query["speedScale"] = 1.18
                query["pauseLengthScale"] = 0.7
                query["outputSamplingRate"] = 24000
                query["outputStereo"] = False
                raw = _post_json(f"{VOICEVOX_URL}/synthesis?speaker={self.speaker}", query, timeout=timeout)
            except Exception as exc:
                self.log(f"日语合成失败：{exc}")
                return None, 0
        return wav_bytes_to_float32(raw)


# ---------------------------------------------------------------- 中文播报
class SapiTTS:
    """Windows 系统语音（默认 Huihui 中文女声）。"""

    def __init__(self, voice_hint="Huihui", rate=3, log=print):
        self.log = log
        self.rate = rate
        self.lock = threading.Lock()
        self.voice = None
        try:
            import win32com.client

            self.win32 = win32com.client
            self.voice = self._pick(voice_hint)
            self.log(f"中文播报音色：{self.voice}")
            if self.voice:
                self.warmup()
        except Exception as exc:
            self.log(f"系统语音不可用：{exc}")

    def warmup(self):
        t0 = time.time()
        audio, sr = self.synth("你好，请多关照。")
        cost = (time.time() - t0) * 1000
        if audio is None:
            self.log("中文播报预热失败")
        else:
            self.log(f"中文播报预热完成（{cost:.0f}ms）")

    def _pick(self, hint):
        try:
            sp = self.win32.Dispatch("SAPI.SpVoice")
            for v in sp.GetVoices():
                desc = v.GetDescription()
                if hint.lower() in desc.lower():
                    return desc
            for v in sp.GetVoices():
                if "Chinese" in v.GetDescription() or "中文" in v.GetDescription():
                    return v.GetDescription()
        except Exception:
            pass
        return None

    def synth(self, text, timeout=20):
        if not text.strip() or not self.voice:
            return None, 0
        with self.lock:
            tmp = os.path.join(tempfile.gettempdir(), f"zh_tts_{int(time.time() * 1000)}.wav")
            try:
                sp = self.win32.Dispatch("SAPI.SpVoice")
                for v in sp.GetVoices():
                    if v.GetDescription() == self.voice:
                        sp.Voice = v
                        break
                sp.Rate = self.rate
                stream = self.win32.Dispatch("SAPI.SpFileStream")
                stream.Open(tmp, 3, False)
                sp.AudioOutputStream = stream
                sp.Speak(text)
                stream.Close()
                with open(tmp, "rb") as f:
                    raw = f.read()
            except Exception as exc:
                self.log(f"中文合成失败：{exc}")
                return None, 0
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        return wav_bytes_to_float32(raw)
