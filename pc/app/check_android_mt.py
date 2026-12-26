"""用安卓端分词（SpTokenizer.kt 逻辑）产生的 id 直接喂 ONNX，
对比 MarianTokenizer 的译文，判断分词差异是否真的影响质量。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from check_android_assets import CASES, KotlinSp  # noqa: E402
from export_onnx import greedy_ort, load_tokenizer  # noqa: E402

ASSETS = os.path.join(ROOT, "android", "app", "src", "main", "assets")


def main():
    for tag in ("zh-ja", "ja-zh"):
        d = os.path.join(ASSETS, "mt", tag)
        raw = os.path.join(ROOT, "models", "mt_raw", "opus-mt-" + tag)
        ref = load_tokenizer(raw, tag)
        mine = KotlinSp(
            os.path.join(d, "sp_vocab.json"),
            os.path.join(d, "vocab.json"),
            os.path.join(d, "config.json"),
        )
        enc = os.path.join(d, "encoder_model.onnx")
        dec = os.path.join(d, "decoder_model.onnx")
        eos, start = mine.eos, mine.start
        print("=" * 72)
        print(tag)
        for text in CASES[tag]:
            a = ref(text, return_tensors="np")["input_ids"][0].tolist()
            b = mine.encode(text)
            ta = ref.decode(greedy_ort(enc, dec, a, eos, start), skip_special_tokens=True)
            tb = ref.decode(greedy_ort(enc, dec, b, eos, start), skip_special_tokens=True)
            print(f"  原文: {text}")
            print(f"  Python分词 → {ta}")
            print(f"  安卓分词   → {tb}")
            print()


if __name__ == "__main__":
    main()
