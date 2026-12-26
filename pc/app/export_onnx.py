"""手动把 Marian 中日模型导出为 ONNX（encoder + decoder 含 lm_head），再做 int8 动态量化。

不用 optimum 的导出器：它这一步会去保存分词器并报 AttributeError。
手工导出的另一个好处是 decoder 的输出直接就是 logits（已叠上 final_logits_bias），
安卓端拿最后一行做 argmax 就行。
"""
import json
import os
import shutil
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "models", "mt_raw")
OUT = os.path.join(ROOT, "models", "mt")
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


class Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.enc = m.model.encoder

    def forward(self, input_ids, attention_mask):
        return self.enc(input_ids=input_ids, attention_mask=attention_mask)[0]


class Dec(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, encoder_hidden_states, encoder_attention_mask):
        h = self.m.model.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
        )[0]
        return self.m.lm_head(h) + self.m.final_logits_bias


def load_tokenizer(local, tag):
    """MarianTokenizer 内部用 sentencepiece 打开 .spm，路径带中文会失败，
    所以把分词器文件拷到纯英文的临时目录再加载。"""
    import shutil
    import tempfile

    from transformers import MarianTokenizer

    tmp = os.path.join(tempfile.gettempdir(), "mt_tok_" + tag)
    os.makedirs(tmp, exist_ok=True)
    for f in (
        "source.spm", "target.spm", "vocab.json", "tokenizer_config.json",
        "special_tokens_map.json", "config.json",
    ):
        src = os.path.join(local, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(tmp, f))
    return MarianTokenizer.from_pretrained(tmp)


def export_sp_vocab(spm_path, out_path):
    import sentencepiece as spm

    # 路径里有中文，sentencepiece 的 LoadFromFile 在 Windows 上会 NOT_FOUND，
    # 所以读成字节交给 model_proto。
    with open(spm_path, "rb") as f:
        proto = f.read()
    sp = spm.SentencePieceProcessor(model_proto=proto)
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    scores = [float(sp.get_score(i)) for i in range(sp.get_piece_size())]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"pieces": pieces, "scores": scores}, f, ensure_ascii=False)
    return len(pieces)


def greedy_ort(enc_path, dec_path, input_ids, eos_id, start_id, max_new=64):
    import onnxruntime as ort

    se = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])
    ids = np.asarray([input_ids], dtype=np.int64)
    mask = np.ones_like(ids)
    hidden = se.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    gen = [start_id]
    for _ in range(max_new):
        out = sd.run(
            None,
            {
                "input_ids": np.asarray([gen], dtype=np.int64),
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": mask,
            },
        )[0]
        nxt = int(np.argmax(out[0, -1]))
        if nxt == eos_id:
            break
        gen.append(nxt)
    return gen[1:]


def main():
    from transformers import MarianMTModel, MarianTokenizer

    for repo, tag in PAIRS:
        print("=" * 66)
        print(f"{repo}  →  {tag}")
        local = os.path.join(RAW, repo.split("/")[-1])
        need = os.path.join(local, "pytorch_model.bin")
        if not (os.path.exists(need) and os.path.exists(os.path.join(local, "source.spm"))):
            from huggingface_hub import snapshot_download

            os.makedirs(local, exist_ok=True)
            snapshot_download(
                repo,
                allow_patterns=["*.json", "*.spm", "*.bin"],
                local_dir=local,
            )
        model = MarianMTModel.from_pretrained(local).eval()
        tok = load_tokenizer(local, tag)
        cfg = model.config
        d = cfg.d_model
        print(f"  d_model={d} layers={cfg.encoder_layers}/{cfg.decoder_layers} vocab={cfg.vocab_size}")

        save_dir = os.path.join(OUT, tag)
        os.makedirs(save_dir, exist_ok=True)
        enc_f = os.path.join(save_dir, "encoder_model.onnx")
        dec_f = os.path.join(save_dir, "decoder_model.onnx")

        B, S, T = 1, 8, 4
        ids = torch.ones(B, S, dtype=torch.long)
        am = torch.ones(B, S, dtype=torch.long)
        eh = torch.randn(B, S, d)
        dids = torch.ones(B, T, dtype=torch.long)

        t0 = time.time()
        if os.path.exists(enc_f) and os.path.getsize(enc_f) > 100e6:
            print(f"  encoder 已存在，跳过导出  {os.path.getsize(enc_f)/1e6:.0f}MB")
        else:
            torch.onnx.export(
                Enc(model), (ids, am), enc_f,
                input_names=["input_ids", "attention_mask"],
                output_names=["last_hidden_state"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "src_len"},
                    "attention_mask": {0: "batch", 1: "src_len"},
                    "last_hidden_state": {0: "batch", 1: "src_len"},
                },
                opset_version=15,
                do_constant_folding=True,
                dynamo=False,
            )
            print(f"  encoder 导出 {time.time() - t0:.1f}s  {os.path.getsize(enc_f)/1e6:.0f}MB")

        t0 = time.time()
        if os.path.exists(dec_f) and os.path.getsize(dec_f) > 100e6:
            print(f"  decoder 已存在，跳过导出  {os.path.getsize(dec_f)/1e6:.0f}MB")
        else:
            torch.onnx.export(
                Dec(model), (dids, eh, am), dec_f,
                input_names=["input_ids", "encoder_hidden_states", "encoder_attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "tgt_len"},
                    "encoder_hidden_states": {0: "batch", 1: "src_len"},
                    "encoder_attention_mask": {0: "batch", 1: "src_len"},
                    "logits": {0: "batch", 1: "tgt_len"},
                },
                opset_version=15,
                do_constant_folding=True,
                dynamo=False,
            )
            print(f"  decoder 导出 {time.time() - t0:.1f}s  {os.path.getsize(dec_f)/1e6:.0f}MB")

        shutil.copy(os.path.join(local, "source.spm"), os.path.join(save_dir, "source.spm"))
        shutil.copy(os.path.join(local, "target.spm"), os.path.join(save_dir, "target.spm"))
        shutil.copy(os.path.join(local, "vocab.json"), os.path.join(save_dir, "vocab.json"))
        shutil.copy(os.path.join(local, "config.json"), os.path.join(save_dir, "config.json"))
        n = export_sp_vocab(os.path.join(local, "source.spm"), os.path.join(save_dir, "sp_vocab.json"))
        print(f"  分词表 {n} piece")

        # fp32 质量基线
        eos = cfg.eos_token_id
        start = cfg.decoder_start_token_id if cfg.decoder_start_token_id is not None else cfg.pad_token_id
        print("  fp32 译文：")
        for text in TEST[tag]:
            src = tok(text, return_tensors="np")["input_ids"][0].tolist()
            t1 = time.time()
            gen = greedy_ort(enc_f, dec_f, src, eos, start)
            txt = tok.decode(gen, skip_special_tokens=True)
            print(f"    {text}")
            print(f"    → {txt}   ({(time.time()-t1)*1000:.0f}ms)")

        # int8 动态量化
        import tempfile

        from onnxruntime.quantization import QuantType, quantize_dynamic

        qenc = os.path.join(save_dir, "encoder_int8.onnx")
        qdec = os.path.join(save_dir, "decoder_int8.onnx")

        def quantize_safe(src, dst):
            if os.path.exists(dst) and os.path.getsize(dst) > 1e6:
                print(f"    已有 {os.path.basename(dst)}，跳过")
                return
            # onnxruntime 的 shape 推断要落地临时文件，中文路径会失败，
            # 所以在纯英文临时目录里转一道。
            work = tempfile.mkdtemp(prefix="quant_")
            s = os.path.join(work, "in.onnx")
            d = os.path.join(work, "out.onnx")
            shutil.copy(src, s)
            quantize_dynamic(s, d, weight_type=QuantType.QUInt8)
            shutil.move(d, dst)
            shutil.rmtree(work, ignore_errors=True)

        t0 = time.time()
        quantize_safe(enc_f, qenc)
        quantize_safe(dec_f, qdec)
        print(f"  量化 {time.time()-t0:.1f}s  encoder {os.path.getsize(qenc)/1e6:.0f}MB  decoder {os.path.getsize(qdec)/1e6:.0f}MB")

        print("  int8 译文：")
        for text in TEST[tag]:
            src = tok(text, return_tensors="np")["input_ids"][0].tolist()
            t1 = time.time()
            gen = greedy_ort(qenc, qdec, src, eos, start)
            txt = tok.decode(gen, skip_special_tokens=True)
            print(f"    {text}")
            print(f"    → {txt}   ({(time.time()-t1)*1000:.0f}ms)")

        total = sum(os.path.getsize(os.path.join(save_dir, f)) for f in os.listdir(save_dir))
        print(f"  目录合计 {total/1e6:.0f}MB")


if __name__ == "__main__":
    main()
