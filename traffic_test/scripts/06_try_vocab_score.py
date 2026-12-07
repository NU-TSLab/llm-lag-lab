# 06_try_vocab_score.py
# 新しい専門用語辞書（work/terms/traffic_technical_terms.*）で、理解度推定の専門語彙難易度を試しに計算する。
# Test_system/estimation_v2.py の VocabScorer を読み込み（変更はしない）、辞書だけをこのフォルダのものに差し替えて使う。
# 実行: nice -n 10 ../rakuten-env/bin/python scripts/06_try_vocab_score.py ["入力文" ...]   （traffic_test で）
import sys

sys.dont_write_bytecode = True  # Test_system に .pyc を作らない

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
LLM_MAIN = ROOT.parent
sys.path.insert(0, str(LLM_MAIN))
sys.path.insert(0, str(LLM_MAIN / "Test_system"))
import estimation_v2 as ev  # noqa: E402

TERMS = ROOT / "work" / "terms"
DEFAULT = [
    "信号が一回りする時間って何？",
    "サイクル長ってなんですか",
    "交通容量はどうやって計算するの",
    "有効青時間と飽和交通流率から交通容量を求める式を教えて",
    "オフセットを設定する理由は？",
    "右折車線から車があふれるのはなぜ",
    "感応制御と定周期制御の違いは？",
    "損失時間が増えると何が困るの",
]


class TrafficVocabScorer(ev.VocabScorer):
    def __init__(self, embedder):
        rows = json.load(open(TERMS / "traffic_technical_terms.json", encoding="utf-8"))
        self.level = {r["term"]: int(r["level"]) for r in rows}
        self.terms = [r["term"] for r in rows]
        e = np.load(TERMS / "traffic_technical_terms_emb.npy").astype(np.float32)
        self.emb = e / np.linalg.norm(e, axis=1, keepdims=True)
        self.embedder = embedder
        self.bccwj = ev._load_bccwj()


def main():
    import torch
    torch.set_num_threads(8)
    from embedding_utils import PlamoEmbedder
    sc = TrafficVocabScorer(PlamoEmbedder())
    for text in sys.argv[1:] or DEFAULT:
        _, res = sc.trace(text)
        print(f"\n■ {text}\n  専門語彙難易度 = {res['score']}")
        for s in res["terms"]:
            print(f"   - {s['term']}: {s['value']}  （{s['note']}）")


if __name__ == "__main__":
    main()
