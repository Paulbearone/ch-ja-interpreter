"""音频采集、断句与播放。

两个音源：
  mic  —— 本机麦克风（面对面时同时收双方的说话声）
  loop —— 系统声音回环（线上会议里对方的声音，走 WASAPI loopback）
"""
import queue
import threading
import time

import numpy as np
import sounddevice as sd

SR = 16000
BLOCK = 1600  # 100ms


class Segmenter:
    """能量门限断句：静音超过阈值即切句，带 preroll 防止吞掉首字。"""

    def __init__(self, sr=SR, silence_ms=600, min_speech_ms=350,
                 max_seg_s=12.0, threshold=0.010, preroll_ms=250):
        self.sr = sr
        self.silence_frames = int(sr * silence_ms / 1000)
        self.min_speech = int(sr * min_speech_ms / 1000)
        self.max_seg = int(sr * max_seg_s)
        self.threshold = threshold
        self.preroll = int(sr * preroll_ms / 1000)
        self.buf = []
        self.buf_len = 0
        self.speaking = False
        self.silence = 0
        self.pre = []

    def set_threshold(self, value):
        self.threshold = max(0.001, float(value))

    def push(self, chunk):
        out = []
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return out
        rms = float(np.sqrt(np.mean(chunk ** 2)) + 1e-9)
        voiced = rms > self.threshold

        if not self.speaking:
            self.pre.append(chunk)
            keep = max(1, int(self.preroll // max(chunk.size, 1)) + 2)
            if len(self.pre) > keep:
                self.pre = self.pre[-keep:]
            if voiced:
                self.speaking = True
                self.buf = list(self.pre)
                self.buf_len = sum(c.size for c in self.buf)
                self.silence = 0
                self.pre = []
            return out

        self.buf.append(chunk)
        self.buf_len += chunk.size
        self.silence = 0 if voiced else self.silence + chunk.size

        if self.silence >= self.silence_frames or self.buf_len >= self.max_seg:
            audio = np.concatenate(self.buf) if self.buf else np.zeros(0, np.float32)
            self.buf, self.buf_len = [], 0
            self.speaking, self.silence, self.pre = False, 0, []
            if audio.size >= self.min_speech:
                out.append(audio)
        return out

    def flush(self):
        """强制吐出当前缓冲（点停止时用）。"""
        if self.speaking and self.buf_len >= self.min_speech:
            audio = np.concatenate(self.buf)
            self.buf, self.buf_len = [], 0
            self.speaking, self.silence, self.pre = False, 0, []
            return [audio]
        self.buf, self.buf_len = [], 0
        self.speaking, self.silence, self.pre = False, 0, []
        return []


class MicCapture:
    """麦克风采集。"""

    def __init__(self, on_segment, on_level=None, device=None, log=print):
        self.on_segment = on_segment
        self.on_level = on_level
        self.device = device
        self.log = log
        self.seg = Segmenter()
        self.stopped = False
        self.stream = None
        self.mute_flag = lambda: False
        self._last_level = 0.0

    def start(self):
        self.stopped = False
        self.stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK,
            device=self.device, callback=self._cb,
        )
        self.stream.start()

    def _cb(self, indata, frames, time_info, status):
        if self.stopped or self.mute_flag():
            return
        chunk = indata[:, 0].copy()
        now = time.time()
        if self.on_level and now - self._last_level > 0.15:
            self._last_level = now
            self.on_level(float(np.sqrt(np.mean(chunk ** 2))))
        for utt in self.seg.push(chunk):
            self.on_segment(utt, time.time())

    def stop(self):
        self.stopped = True
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        for utt in self.seg.flush():
            self.on_segment(utt, time.time())


class LoopbackCapture(threading.Thread):
    """系统声音采集（WASAPI loopback）。不需要装虚拟声卡。"""

    def __init__(self, on_segment, on_level=None, log=print):
        super().__init__(daemon=True)
        self.on_segment = on_segment
        self.on_level = on_level
        self.log = log
        self.seg = Segmenter()
        self.stop_ev = threading.Event()
        self.mute_flag = lambda: False
        self._last_level = 0.0
        self.mode = None

    def run(self):
        try:
            import soundcard as sc
        except Exception as exc:
            self.log(f"系统声音组件不可用：{exc}")
            return
        speaker = sc.default_speaker()
        mic = sc.get_microphone(id=str(speaker.id), include_loopback=True)
        # 优先 16k 直接采；不行就 48k 再抽取
        for rate, step in ((SR, 1), (48000, 3)):
            if self.stop_ev.is_set():
                return
            try:
                with mic.recorder(samplerate=rate, channels=2, blocksize=BLOCK * step) as rec:
                    self.mode = f"{rate}Hz"
                    self.log(f"系统声音已接入（{self.mode}）")
                    while not self.stop_ev.is_set():
                        data = rec.record(numframes=BLOCK * step)
                        if data is None or len(data) == 0:
                            continue
                        chunk = data.mean(axis=1).astype(np.float32)
                        if step > 1:
                            n = (chunk.size // step) * step
                            chunk = chunk[:n].reshape(-1, step).mean(axis=1)
                        if self.mute_flag():
                            continue
                        now = time.time()
                        if self.on_level and now - self._last_level > 0.15:
                            self._last_level = now
                            self.on_level(float(np.sqrt(np.mean(chunk ** 2))))
                        for utt in self.seg.push(chunk):
                            self.on_segment(utt, time.time())
                return
            except Exception as exc:
                self.log(f"系统声音 {rate}Hz 接入失败：{exc}")
        self.log("系统声音接入失败，请确认有正在播放的音频设备")

    def stop(self):
        self.stop_ev.set()
        for utt in self.seg.flush():
            self.on_segment(utt, time.time())


class Player(threading.Thread):
    """播报播放器（独立线程）。

    - 播报不阻塞识别与翻译，连续说话时不会排队等播放
    - 队列满时丢弃最旧的待播句子，保证听到的总是最新的
    - playing 标志用于在播放期间抑制麦克风，避免自己的译文被再次识别
    """

    def __init__(self, log=print, max_queue=2):
        super().__init__(daemon=True)
        self.log = log
        self.queue = queue.Queue(maxsize=max_queue)
        self.playing = False
        self.stop_ev = threading.Event()
        self._cur_id = None

    def enqueue(self, audio, sr, item_id=None, on_done=None):
        if audio is None or len(audio) == 0:
            return
        try:
            self.queue.put_nowait((audio, sr, item_id, on_done))
        except queue.Full:
            try:
                self.queue.get_nowait()
                self.log("播报积压，丢弃一句过时的译文")
                self.queue.put_nowait((audio, sr, item_id, on_done))
            except Exception:
                pass

    def run(self):
        while not self.stop_ev.is_set():
            try:
                audio, sr, item_id, on_done = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self.playing = True
            t0 = time.time()
            try:
                peak = float(np.max(np.abs(audio))) or 1.0
                normalized = (audio / max(peak, 0.98) * 0.95).astype(np.float32)
                sd.play(normalized, sr, blocking=True)
            except Exception as exc:
                self.log(f"播放失败：{exc}")
            finally:
                self.playing = False
            if on_done:
                try:
                    on_done(item_id, time.time() - t0)
                except Exception:
                    pass

    def stop(self):
        self.stop_ev.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            sd.stop()
        except Exception:
            pass
        self.stop_ev.clear()


def list_input_devices():
    out = []
    try:
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0:
                out.append({"id": i, "name": d["name"], "channels": d["max_input_channels"]})
    except Exception:
        pass
    return out
