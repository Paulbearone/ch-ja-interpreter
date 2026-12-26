"""生成两段 16k 单声道测试语音，供安卓端内置自测使用。

中文用系统 SAPI（胡慧），日语用 VOICEVOX（玄野武宏），
两者都需要的格式：16 kHz / 16 bit / 单声道。
"""
import audioop
import io
import os
import wave

import urllib.parse
import urllib.request

import win32com.client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "android", "app", "src", "main", "assets", "test")
os.makedirs(OUT, exist_ok=True)

ZH = "下个月的检测安排需要提前确认。"
JA = "来月の試験日程を確認させてください。"


def sapi_zh(text, path):
    stream = win32com.client.Dispatch("SAPI.SpFileStream")
    fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
    fmt.Type = 34  # SAFT16kHz16BitMono
    stream.Format = fmt
    stream.Open(path, 3)  # SSFMCreateForWrite
    voice = win32com.client.Dispatch("SAPI.SpVoice")
    for v in voice.GetVoices():
        if "Huihui" in v.GetDescription():
            voice.Voice = v
            break
    voice.AudioOutputStream = stream
    voice.Speak(text)
    stream.Close()
    voice.AudioOutputStream = None


def vv_ja(text, path, speaker=11):
    url = "http://127.0.0.1:50021/audio_query?text={}&speaker={}".format(
        urllib.parse.quote(text), speaker
    )
    query = urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=30).read()
    req = urllib.request.Request(
        "http://127.0.0.1:50021/synthesis?speaker={}".format(speaker),
        data=query,
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    raw = urllib.request.urlopen(req, timeout=120).read()
    with wave.open(io.BytesIO(raw)) as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    conv, _ = audioop.ratecv(
        frames, params.sampwidth, params.nchannels, params.framerate, 16000, None
    )
    if params.nchannels == 2:
        conv = audioop.tomono(conv, params.sampwidth, 0.5, 0.5)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(conv)


def resample_to_16k(path):
    """SAPI 有时不听 SpAudioFormat 的设置，统一再转一次。"""
    with wave.open(path) as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    if params.framerate == 16000 and params.nchannels == 1:
        return
    conv, _ = audioop.ratecv(
        frames, params.sampwidth, params.nchannels, params.framerate, 16000, None
    )
    if params.nchannels == 2:
        conv = audioop.tomono(conv, params.sampwidth, 0.5, 0.5)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(params.sampwidth)
        w.setframerate(16000)
        w.writeframes(conv)


def report(path):
    with wave.open(path) as w:
        sec = w.getnframes() / w.getframerate()
        print(
            "  {}  {}Hz {}ch {}bit  {:.2f}s  {:.0f}KB".format(
                os.path.basename(path),
                w.getframerate(),
                w.getnchannels(),
                w.getsampwidth() * 8,
                sec,
                os.path.getsize(path) / 1024,
            )
        )


if __name__ == "__main__":
    zh = os.path.join(OUT, "zh.wav")
    ja = os.path.join(OUT, "ja.wav")
    sapi_zh(ZH, zh)
    resample_to_16k(zh)
    report(zh)
    vv_ja(JA, ja)
    report(ja)
    print("中文：", ZH)
    print("日文：", JA)
