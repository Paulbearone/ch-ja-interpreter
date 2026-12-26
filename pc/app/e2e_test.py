"""真实回环端到端测试：播放一段日语语音 → 系统声音通道抓取 → 识别 → 翻译 → 播报。

运行前需先启动 app/main.py。
"""
import asyncio
import json
import os
import sys
import time
import wave

import numpy as np
import sounddevice as sd
import websockets

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNTIME = os.path.join(ROOT, "runtime")
WS = "ws://127.0.0.1:8765/ws"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


async def main():
    wav_path = os.path.join(RUNTIME, sys.argv[1] if len(sys.argv) > 1 else "test_ja.wav")
    audio, sr = read_wav(wav_path)
    print(f"测试音频: {os.path.basename(wav_path)}  {len(audio)/sr:.2f}s")

    async with websockets.connect(WS, max_size=None) as ws:
        init = json.loads(await ws.recv())
        state = init.get("state")
        print(f"服务状态: {state}")
        deadline = time.time() + 120
        while state != "ready" and time.time() < deadline:
            msg = json.loads(await asyncio.wait_for(ws.recv(), 120))
            if msg["type"] == "state":
                state = msg["state"]
                print(f"服务状态: {state}")
            elif msg["type"] == "log":
                print(f"  [服务] {msg['msg']}")
        if state != "ready":
            print("服务未就绪，退出")
            return

        await ws.send(json.dumps({"cmd": "start", "cfg": {"mode": "loop", "speak": True}}))
        await asyncio.sleep(2.5)

        print("开始播放日语测试音频…")
        sd.play((audio * 0.75).astype(np.float32), sr, blocking=False)

        results = []
        t_start = time.time()
        while time.time() - t_start < 35:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 3))
            except asyncio.TimeoutError:
                continue
            t = msg.get("type")
            if t == "subtitle":
                results.append(msg)
                print(f"\n  ✓ [{msg['src_lang']}→{msg['tgt_lang']}] 延迟 {msg['latency_ms']/1000:.1f}s")
                print(f"    原文: {msg['src']}")
                print(f"    译文: {msg['tgt']}")
            elif t == "tts":
                print(f"    (语音合成 {msg['ms']}ms)")
            elif t == "spoken":
                print(f"    (播报完毕 {msg['play_ms']}ms)")
            elif t == "log":
                print(f"  [服务] {msg['msg']}")

        await ws.send(json.dumps({"cmd": "stop"}))
        print(f"\n共收到 {len(results)} 条字幕")
        if not results:
            print("未识别到内容——检查系统声音是否被正确抓取")


if __name__ == "__main__":
    asyncio.run(main())
