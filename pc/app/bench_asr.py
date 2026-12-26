"""下载并验证 faster-whisper 模型：中文/日语识别质量与实时倍率。"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, HERE)

from _boot import register_cuda_dlls

register_cuda_dlls()

from faster_whisper import WhisperModel

name = sys.argv[1] if len(sys.argv) > 1 else "medium"
wavs = sys.argv[2:]

t0 = time.time()
print(f"正在加载模型 {name}（首次会从镜像下载，请稍等）...")
model = WhisperModel(
    name,
    device="cuda",
    compute_type="int8_float16",
    download_root=MODELS,
    cpu_threads=8,
    num_workers=1,
)
print(f"模型加载完成，耗时 {time.time() - t0:.1f}s")

for wav in wavs:
    if not os.path.exists(wav):
        print(f"跳过（不存在）: {wav}")
        continue
    print(f"\n--- {os.path.basename(wav)} ---")
    best = None
    for attempt in range(2):
        t1 = time.time()
        segments, info = model.transcribe(
            wav, beam_size=1, vad_filter=True, condition_on_previous_text=False
        )
        segs = list(segments)
        dur = time.time() - t1
        rtf = info.duration / dur if dur else 0
        print(
            f"  第{attempt + 1}次: 语言={info.language}({info.language_probability:.2f}) "
            f"音频{info.duration:.1f}s 识别{dur:.2f}s 实时倍率{rtf:.2f}x"
        )
        for s in segs:
            print(f"    [{s.start:.2f}-{s.end:.2f}] {s.text.strip()}")
        if best is None or rtf > best:
            best = rtf
    print(f"  最佳实时倍率: {best:.2f}x")
