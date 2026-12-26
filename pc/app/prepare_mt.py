"""把 Helsinki opus-mt 中日模型转成 ONNX + int8 量化，供安卓端离线使用。

产物（models/mt/<方向>/）：
  encoder_model.onnx / decoder_model.onnx   给 onnxruntime-android
  sp_vocab.json                              SentencePiece 的 piece + 分数
  vocab.json                                 token → id
  config.json                                解码起始 token 等
  tokenizer.json                             留档
  source.spm / target.spm                    原始分词器（留档）
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "mt")
RAW = os.path.join(ROOT, "models", "mt_raw")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

PAIRS = [
    ("shun89/opus-mt-zh-ja", "zh-ja"),
    ("shun89/opus-mt-ja-zh", "ja-zh"),
]

TEST = {
    "zh-ja": [
        "今天我们主要讨论产品在中国注册的进度。",
        "下个月的检测安排需要提前确认。",
        "这个方案的风险在于样本量不足。",
        "请把相关资料发给我。",
    ],
    "ja-zh": [
        "本日は中国での製品登録の進捗について話し合いましょう。",
        "来月の試験日程を確認させてください。",
        "この資料を送っていただけますか。",
        "サンプル数が足りない点がリスクです。",
    ],
}


def export_sp_vocab(spm_path, out_path):
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=spm_path)
    pieces, scores = [], []
    for i in range(sp.get_piece_size()):
        pieces.append(sp.id_to_piece(i))
        scores.append(float(sp.get_score(i)))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"pieces": pieces, "scores": scores}, f, ensure_ascii=False)
    return len(pieces)


def main():
    from huggingface_hub import snapshot_download
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from transformers import AutoTokenizer
    import numpy as np
    import onnxruntime as ort

    for repo, tag in PAIRS:
        print("=" * 64)
        print(f"处理 {repo}")
        local = os.path.join(RAW, repo.split("/")[-1])
        os.makedirs(local, exist_ok=True)
        snapshot_download(
            repo,
            allow_patterns=["*.json", "*.spm", "*.bin", "*.txt", "*.model"],
            local_dir=local,
        )
        print("  原始模型已下载")

        t0 = time.time()
        model = ORTModelForSeq2SeqLM.from_pretrained(local, export=True)
        print(f"  ONNX 导出完成 {time.time() - t0:.1f}s")

        save_dir = os.path.join(OUT, tag)
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)

        tok = AutoTokenizer.from_pretrained(local)
        tok.save_pretrained(save_dir)

        import shutil
        for f in os.listdir(local):
            if f.endswith(".spm"):
                shutil.copy(os.path.join(local, f), os.path.join(save_dir, f))

        n_pieces = export_sp_vocab(
            os.path.join(local, "source.spm"), os.path.join(save_dir, "sp_vocab.json")
        )
        print(f"  导出分词表 {n_pieces} 个 piece")

        # 质量与速度
        print("  翻译测试：")
        times = []
        for text in TEST[tag]:
            t1 = time.time()
            inputs = tok([text], return_tensors="pt")
            with __import__("torch").no_grad():
                out = model.generate(**inputs, max_new_tokens=128, num_beams=1)
            txt = tok.batch_decode(out, skip_special_tokens=True)[0]
            cost = time.time() - t1
            times.append(cost)
            print(f"    {text}")
            print(f"    → {txt}   ({cost * 1000:.0f}ms)")
        print(f"  平均 {sum(times) / len(times) * 1000:.0f}ms")

        # 列出 ONNX 的输入输出名，Kotlin 端按这个对接
        for onnx_file in ("encoder_model.onnx", "decoder_model.onnx"):
            p = os.path.join(save_dir, onnx_file)
            if os.path.exists(p):
                sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
                print(f"  {onnx_file}")
                print(f"    输入: {[i.name for i in sess.get_inputs()]}")
                print(f"    输出: {[o.name for o in sess.get_outputs()]}")

        total = 0
        for f in sorted(os.listdir(save_dir)):
            p = os.path.join(save_dir, f)
            total += os.path.getsize(p)
            if os.path.getsize(p) > 1024 * 1024:
                print(f"    {f:28} {os.path.getsize(p)/1024/1024:6.1f} MB")
        print(f"  目录合计 {total/1024/1024:.0f} MB")


if __name__ == "__main__":
    main()
