"""端到端自测：不用麦克风，直接把合成语音喂进识别→翻译→播报链路，量每一段耗时。"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from _boot import register_cuda_dlls

register_cuda_dlls()

import engines

SR = 16000
RUNTIME = os.path.join(ROOT, "runtime")


def load_wav(path, target_sr=SR):
    with open(path, "rb") as f:
        raw = f.read()
    audio, sr = engines.wav_bytes_to_float32(raw)
    if sr != target_sr and len(audio):
        n = int(len(audio) * target_sr / sr)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio, target_sr


def main():
    print("=" * 60)
    print(" 端到端自测")
    print("=" * 60)

    t = time.time()
    asr = engines.ASREngine(model_name="medium")
    print(f"[加载] 识别引擎 {time.time() - t:.1f}s")

    t = time.time()
    mt = engines.Translator()
    print(f"[加载] 翻译引擎 {time.time() - t:.1f}s")

    t = time.time()
    tts_ja = engines.VoiceVoxTTS()
    tts_zh = engines.SapiTTS()
    print(f"[加载] 语音合成 {time.time() - t:.1f}s")

    cases = [
        ("test_zh.wav", "zh", "ja"),
        ("test_ja.wav", "ja", "zh"),
    ]

    rows = []
    for fname, src_lang, tgt_lang in cases:
        path = os.path.join(RUNTIME, fname)
        if not os.path.exists(path):
            print(f"跳过（缺失）: {fname}")
            continue
        audio, _ = load_wav(path)
        dur = len(audio) / SR
        print(f"\n--- {fname}  音频 {dur:.2f}s ---")

        # 识别（不锁语言，模拟自动判断）
        t0 = time.time()
        text, detected, prob = asr.transcribe(audio, language=None)
        asr_ms = (time.time() - t0) * 1000
        print(f"  识别 {asr_ms:.0f}ms  检测={detected}({prob:.2f})  → {text}")

        # 翻译
        t0 = time.time()
        out = mt.translate(text, tgt_lang)
        mt_ms = (time.time() - t0) * 1000
        print(f"  翻译 {mt_ms:.0f}ms  → {out}")

        # 播报
        t0 = time.time()
        tts = tts_ja if tgt_lang == "ja" else tts_zh
        pcm, sr = tts.synth(out)
        tts_ms = (time.time() - t0) * 1000
        pcm_dur = (len(pcm) / sr) if pcm is not None and sr else 0
        print(f"  合成 {tts_ms:.0f}ms  音频 {pcm_dur:.2f}s")

        total = asr_ms + mt_ms + tts_ms
        rows.append((fname, dur, asr_ms, mt_ms, tts_ms, total))

        if pcm is not None:
            out_path = os.path.join(RUNTIME, f"selftest_out_{tgt_lang}.wav")
            import wave
            with wave.open(out_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
            print(f"  播报音频已存: {out_path}")

    print("\n" + "=" * 60)
    print(f"{'用例':<16}{'音频':>7}{'识别':>8}{'翻译':>8}{'合成':>8}{'合计':>8}")
    for r in rows:
        print(f"{r[0]:<16}{r[1]:>6.1f}s{r[2]:>7.0f}ms{r[3]:>7.0f}ms{r[4]:>7.0f}ms{r[5]:>7.0f}ms")
    if rows:
        avg = sum(r[5] for r in rows) / len(rows)
        print(f"\n处理后段平均 {avg:.0f}ms（不含断句静音判定 600ms）")
        print(f"用户感受到的延迟约 {(avg + 600) / 1000:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
