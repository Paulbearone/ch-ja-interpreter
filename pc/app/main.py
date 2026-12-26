"""中日同传服务端：本地 WebSocket 服务 + 音频流水线编排。

启动：python app/main.py
界面：http://127.0.0.1:8765
"""
import asyncio
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from _boot import register_cuda_dlls

register_cuda_dlls()

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

import audiohub as audio_mod
import engines

SR = audio_mod.SR
PORT = 8765

DEFAULT_CFG = {
    "mode": "face",          # face=面对面单麦自动判语言；online=双通道锁定语言
    "sources": ["mic"],
    "lang_hint": {"mic": None, "loop": "ja"},
    "mic_device": None,
    "speak": True,
    "tts_speaker": 11,
    "zh_voice": "Huihui",
    "silence_ms": 800,
    "threshold": 0.010,
    "mute_while_playing": True,
    "model": "medium",
    "mt_model": "qwen3-4b-local:latest",
}

_loop_holder = {}


class Hub:
    """把后台线程的消息广播到所有已连接的浏览器。"""

    def __init__(self):
        self.clients = set()

    def broadcast(self, payload):
        loop = _loop_holder.get("loop")
        if not loop or not self.clients:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_all(payload), loop)
        except Exception:
            pass

    async def _send_all(self, payload):
        text = json.dumps(payload, ensure_ascii=False)
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


class Pipeline:
    def __init__(self, hub):
        self.hub = hub
        self.state = "loading"
        self.asr = None
        self.mt = None
        self.tts_ja = None
        self.tts_zh = None
        self.player = None
        self.cfg = dict(DEFAULT_CFG)
        self.stop_ev = threading.Event()
        self.seg_queue = queue.Queue(maxsize=8)
        self.captures = []
        self.worker = None
        self.tts_pool = None
        self.seq = 0
        self.last_lang = "zh"
        self.voices = []
        self.stats = {"count": 0, "lat_sum": 0}

    # -------------------------------------------------- 生命周期
    def log(self, msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
        self.hub.broadcast({"type": "log", "msg": msg, "ts": time.time()})

    def load(self):
        try:
            self.log("正在加载语音识别模型…")
            self.asr = engines.ASREngine(model_name=self.cfg["model"], log=self.log)
            self.log("正在连接本机翻译模型…")
            self.mt = engines.Translator(model=self.cfg["mt_model"], log=self.log)
            if not self.mt.available():
                self.log("警告：Ollama 里没找到该翻译模型，翻译会失败")
            self.log("正在连接日语语音引擎…")
            self.tts_ja = engines.VoiceVoxTTS(speaker=self.cfg["tts_speaker"], log=self.log)
            self.voices = self.tts_ja.speakers()
            self.tts_zh = engines.SapiTTS(voice_hint=self.cfg["zh_voice"], log=self.log)
            self.state = "ready"
            self.log("引擎全部就绪，可以开始同传")
        except Exception as exc:
            self.state = "error"
            self.log(f"引擎加载失败：{exc}")
        self.hub.broadcast({"type": "state", "state": self.state, "voices": self.voices})

    def start(self, cfg):
        if self.state != "ready":
            return False, "引擎尚未就绪"
        self.stop()
        self.cfg.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT_CFG})
        if self.cfg["mode"] == "online":
            self.cfg["sources"] = ["loop", "mic"]
            self.cfg["lang_hint"] = {"mic": "zh", "loop": "ja"}
        elif self.cfg["mode"] == "loop":
            self.cfg["sources"] = ["loop"]
            self.cfg["lang_hint"] = {"mic": "zh", "loop": None}
        else:
            self.cfg["sources"] = ["mic"]
            self.cfg["lang_hint"] = {"mic": None, "loop": "ja"}

        self.stop_ev.clear()
        self.seg_queue = queue.Queue(maxsize=8)
        self.captures = []
        self.stats = {"count": 0, "lat_sum": 0}
        self.player = audio_mod.Player(log=self.log)
        self.player.start()
        self.tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

        for src in self.cfg["sources"]:
            ok = self._spawn_capture(src)
            if not ok and src == "loop":
                self.log("提示：系统声音没接上，暂时只能收麦克风")

        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()
        self.state = "running"
        mode_name = {"online": "线上双通道", "loop": "只听系统声音"}.get(self.cfg["mode"], "面对面单麦")
        self.log(f"同传已开始（{mode_name}）")
        self.hub.broadcast({"type": "state", "state": self.state, "cfg": self.cfg})
        return True, "ok"

    def _spawn_capture(self, src):
        try:
            if src == "mic":
                cap = audio_mod.MicCapture(
                    on_segment=self._seg_cb("mic"),
                    on_level=self._level_cb("mic"),
                    device=self.cfg.get("mic_device"),
                    log=self.log,
                )
            else:
                cap = audio_mod.LoopbackCapture(
                    on_segment=self._seg_cb("loop"),
                    on_level=self._level_cb("loop"),
                    log=self.log,
                )
            cap.seg.set_threshold(self.cfg["threshold"])
            cap.seg.silence_frames = int(SR * self.cfg["silence_ms"] / 1000)
            cap.mute_flag = self._should_mute
            if src == "mic":
                cap.start()
            else:
                cap.start()
            self.captures.append((src, cap))
            return True
        except Exception as exc:
            self.log(f"{src} 采集启动失败：{exc}")
            return False

    def _should_mute(self):
        return bool(self.cfg.get("mute_while_playing")) and self.player is not None and self.player.playing

    def _seg_cb(self, src):
        def cb(audio, t):
            try:
                self.seg_queue.put_nowait((src, audio, t))
            except queue.Full:
                try:
                    self.seg_queue.get_nowait()
                    self.seg_queue.put_nowait((src, audio, t))
                except Exception:
                    pass
        return cb

    def _level_cb(self, src):
        def cb(level):
            self.hub.broadcast({"type": "level", "src": src, "v": min(1.0, level * 12)})
        return cb

    def stop(self):
        self.stop_ev.set()
        for _, cap in self.captures:
            try:
                cap.stop()
            except Exception:
                pass
        self.captures = []
        if self.tts_pool is not None:
            self.tts_pool.shutdown(wait=False, cancel_futures=True)
            self.tts_pool = None
        if self.player is not None:
            self.player.stop()
            self.player = None
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=1.0)
        self.worker = None
        if self.state == "running":
            self.state = "ready"
            self.hub.broadcast({"type": "state", "state": self.state})

    # -------------------------------------------------- 处理流水线
    def _worker(self):
        while not self.stop_ev.is_set():
            try:
                src, audio, t_cap = self.seg_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                self._handle(src, audio, t_cap)
            except Exception as exc:
                self.log(f"处理异常：{exc}")

    def _handle(self, src, audio, t_cap):
        lang_hint = self.cfg["lang_hint"].get(src)
        t0 = time.time()
        text, detected, prob = self.asr.transcribe(audio, language=lang_hint)
        asr_ms = (time.time() - t0) * 1000
        if not text:
            return
        src_lang = lang_hint or self._decide(text, detected, prob)
        tgt_lang = "ja" if src_lang == "zh" else "zh"
        self.last_lang = src_lang

        self.seq += 1
        sid = self.seq

        t1 = time.time()
        tgt_text = self.mt.translate(text, tgt_lang)
        mt_ms = (time.time() - t1) * 1000
        if not tgt_text:
            self.log(f"翻译为空，原文：{text}")
            return

        latency = (time.time() - t_cap) * 1000
        self.stats["count"] += 1
        self.stats["lat_sum"] += latency

        self.hub.broadcast({
            "type": "subtitle",
            "id": sid,
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "src": text,
            "tgt": tgt_text,
            "asr_ms": int(asr_ms),
            "mt_ms": int(mt_ms),
            "latency_ms": int(latency),
            "avg_ms": int(self.stats["lat_sum"] / self.stats["count"]),
            "ts": time.time(),
        })

        if not self.cfg["speak"] or self.player is None:
            return
        # 合成放到独立线程，字幕先出、语音随后跟，避免合成卡住下一句识别
        try:
            self.tts_pool.submit(self._speak, sid, tgt_text, tgt_lang)
        except Exception as exc:
            self.log(f"播报任务提交失败：{exc}")

    def _speak(self, sid, text, tgt_lang):
        t2 = time.time()
        if tgt_lang == "ja":
            out, sr = self.tts_ja.synth(text)
        else:
            out, sr = self.tts_zh.synth(text)
        tts_ms = (time.time() - t2) * 1000
        if out is None or len(out) == 0 or self.player is None:
            return
        self.hub.broadcast({"type": "tts", "id": sid, "ms": int(tts_ms)})
        self.player.enqueue(
            out, sr, sid,
            on_done=lambda i, d: self.hub.broadcast(
                {"type": "spoken", "id": i, "play_ms": int(d * 1000)}
            ),
        )

    def _decide(self, text, detected, prob):
        """中文和日语共用汉字，靠假名做二次校验，避免短句被误判。"""
        has_kana = any("\u3040" <= c <= "\u30ff" for c in text)
        if detected == "ja":
            if not has_kana and prob < 0.92:
                return "zh"
            return "ja"
        if detected in ("zh", "yue", "wuu", "nan", "hak"):
            return "zh"
        if detected in ("en", None):
            return self.last_lang if has_kana is False else "ja"
        return "zh"


hub = Hub()
pipeline = Pipeline(hub)
app = FastAPI(title="中日同传")


@app.on_event("startup")
async def on_startup():
    _loop_holder["loop"] = asyncio.get_running_loop()
    threading.Thread(target=pipeline.load, daemon=True).start()


@app.get("/")
async def index():
    return FileResponse(os.path.join(HERE, "ui.html"), media_type="text/html; charset=utf-8")


@app.get("/api/info")
async def info():
    return JSONResponse({
        "state": pipeline.state,
        "cfg": pipeline.cfg,
        "devices": audio_mod.list_input_devices(),
        "voices": pipeline.voices,
        "stats": pipeline.stats,
    })


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    hub.clients.add(ws)
    _loop_holder["loop"] = asyncio.get_running_loop()
    await ws.send_text(json.dumps({
        "type": "init",
        "state": pipeline.state,
        "cfg": pipeline.cfg,
        "devices": audio_mod.list_input_devices(),
        "voices": pipeline.voices,
    }, ensure_ascii=False))
    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except Exception:
                continue
            await handle_cmd(data, ws)
    except WebSocketDisconnect:
        hub.clients.discard(ws)
    except Exception:
        hub.clients.discard(ws)


async def handle_cmd(data, ws):
    cmd = data.get("cmd")
    if cmd == "start":
        loop = asyncio.get_running_loop()
        ok, msg = await loop.run_in_executor(None, pipeline.start, data.get("cfg") or {})
        if not ok:
            await ws.send_text(json.dumps({"type": "error", "msg": msg}, ensure_ascii=False))
    elif cmd == "stop":
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, pipeline.stop)
    elif cmd == "config":
        cfg = data.get("cfg") or {}
        if "tts_speaker" in cfg and pipeline.tts_ja:
            pipeline.tts_ja.speaker = int(cfg["tts_speaker"])
        if "zh_voice" in cfg and pipeline.tts_zh:
            pipeline.tts_zh.voice = pipeline.tts_zh._pick(cfg["zh_voice"]) or pipeline.tts_zh.voice
        pipeline.cfg.update({k: v for k, v in cfg.items() if k in DEFAULT_CFG})
        for _, cap in pipeline.captures:
            if "threshold" in cfg:
                cap.seg.set_threshold(cfg["threshold"])
            if "silence_ms" in cfg:
                cap.seg.silence_frames = int(SR * cfg["silence_ms"] / 1000)
    elif cmd == "ping":
        await ws.send_text(json.dumps({"type": "pong", "ts": time.time()}))


if __name__ == "__main__":
    print("=" * 56)
    print(" 中日同传  界面地址: http://127.0.0.1:8765")
    print("=" * 56, flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
