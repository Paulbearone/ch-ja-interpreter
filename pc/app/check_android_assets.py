"""安卓端交付前自检：

1) 用 Python 复刻 SpTokenizer.kt 的 normalize + unigram Viterbi，
   与 transformers 的 MarianTokenizer 对比 token id，确认分词一致；
2) 确认 ONNX 的输入名与 MtEngine.kt 里用的名字一致；
3) 确认 Vosk 模型 zip 里有 conf/am，能被 findVoskDir 找到；
4) 确认 config.json 里的 decoder_start_token_id。
"""
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from export_onnx import load_tokenizer  # noqa: E402

ASSETS = os.path.join(ROOT, "android", "app", "src", "main", "assets")
MT = os.path.join(ASSETS, "mt")

CASES = {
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


class KotlinSp:
    """照 SpTokenizer.kt 的逻辑重写一遍，用于对照。"""

    def __init__(self, sp_path, vocab_path, cfg_path):
        sp = json.load(open(sp_path, encoding="utf-8"))
        self.score_of = {}
        self.max_len = 1
        for p, s in zip(sp["pieces"], sp["scores"]):
            if p not in self.score_of:
                self.score_of[p] = s
            self.max_len = max(self.max_len, len(p))
        self.max_len = min(self.max_len, 20)
        self.vocab = json.load(open(vocab_path, encoding="utf-8"))
        self.eos = self.vocab.get("</s>", 0)
        self.unk = self.vocab.get("<unk>", 1)
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        self.start = cfg.get("decoder_start_token_id")

    @staticmethod
    def normalize(text):
        import unicodedata

        t = unicodedata.normalize("NFKC", text).strip()
        t = t.replace("\u3000", " ")
        t = " ".join(t.split())
        t = t.replace(" ", "\u2581")
        return "\u2581" + t

    def segment(self, text):
        n = len(text)
        if n == 0:
            return []
        neg = float("-inf")
        best = [neg] * (n + 1)
        back = [-1] * (n + 1)
        best[0] = 0.0
        min_score = min(self.score_of.values()) - 8.0
        for i in range(n):
            if best[i] == neg:
                continue
            limit = min(self.max_len, n - i)
            for ln in range(limit, 0, -1):
                sub = text[i:i + ln]
                sc = self.score_of.get(sub)
                if sc is None:
                    continue
                cand = best[i] + sc
                if cand > best[i + ln]:
                    best[i + ln] = cand
                    back[i + ln] = i
            unk = best[i] + min_score
            if unk > best[i + 1]:
                best[i + 1] = unk
                back[i + 1] = i
        if back[n] == -1:
            return []
        out = []
        pos = n
        while pos > 0:
            st = back[pos]
            if st < 0:
                break
            out.append(text[st:pos])
            pos = st
        out.reverse()
        return out

    def encode(self, text):
        ids = [self.vocab.get(p, self.unk) for p in self.segment(self.normalize(text))]
        ids.append(self.eos)
        return ids


def main():
    print("=" * 70)
    print("1) 分词一致性（Kotlin 逻辑 vs MarianTokenizer）")
    for tag in ("zh-ja", "ja-zh"):
        d = os.path.join(MT, tag)
        raw = os.path.join(ROOT, "models", "mt_raw", "opus-mt-" + tag)
        ref = load_tokenizer(raw, tag)
        mine = KotlinSp(
            os.path.join(d, "sp_vocab.json"),
            os.path.join(d, "vocab.json"),
            os.path.join(d, "config.json"),
        )
        print(f"  [{tag}] decoder_start={mine.start} eos={mine.eos} maxpiece={mine.max_len}")
        ok = 0
        for text in CASES[tag]:
            a = ref(text, return_tensors="np")["input_ids"][0].tolist()
            b = mine.encode(text)
            same = a == b
            ok += 1 if same else 0
            flag = "一致" if same else "不一致"
            print(f"    {flag}  len={len(a)}/{len(b)}  {text[:18]}")
            if not same:
                print(f"      ref={a[:14]}")
                print(f"      kot={b[:14]}")
        print(f"  [{tag}] {ok}/{len(CASES[tag])} 句一致")

    print("=" * 70)
    print("2) ONNX 输入名")
    import onnxruntime as ort

    for tag in ("zh-ja", "ja-zh"):
        d = os.path.join(MT, tag)
        for f in ("encoder_model.onnx", "decoder_model.onnx"):
            p = os.path.join(d, f)
            s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
            print(f"  {tag}/{f}")
            print(f"    in : {[i.name for i in s.get_inputs()]}")
            print(f"    out: {[o.name for o in s.get_outputs()]}")

    print("=" * 70)
    print("3) Vosk 模型包结构")
    for name in ("vosk-cn.zip", "vosk-ja.zip"):
        p = os.path.join(ASSETS, name)
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
        tops = sorted({n.split("/")[0] for n in names if "/" in n})
        has_conf = any(n.endswith("/conf/mfcc.conf") or n.endswith("/conf/model.conf") for n in names)
        has_am = any("/am/" in n for n in names)
        print(f"  {name}: 顶层={tops} conf={has_conf} am={has_am} 条目={len(names)}")


if __name__ == "__main__":
    main()
