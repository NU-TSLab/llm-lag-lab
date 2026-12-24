# 06_build_vocab_db.py
# 05 の抽出結果を minpo_db に格納し、専門語彙を頻出度で3段階に分ける。
#   term_frequency    : 全候補（採否・除外理由つき）
#   specialized_vocab : 採用語のみ。freq_level（GMM境界による3段階）＋ PLaMo 埋め込み
# 3段階の決め方は既存 hindokasika2.py と同じ考え方：log(頻度+1) に3成分GMMを当て、
# 最尤成分が切り替わる点を境界とする（安定化のため n_init=20）。
# 参考として既存方式の固定しきい値（>=10:1, >=3:2, 他:3）も freq_level_fixed に保持する。

import json
import os

import numpy as np
import pandas as pd
import psycopg2
import torch
from sklearn.mixture import GaussianMixture
from transformers import AutoModel, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TERMS = os.path.join(BASE_DIR, "data", "terms")
TARGET = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/minpo_db"
MODEL = "pfnet/plamo-embedding-1b"


class PlamoEmbedder:  # embedding_utils.PlamoEmbedder.encode と同一方式
    def __init__(self, device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).to(device)
        self.model.eval()

    def encode(self, text):
        with torch.no_grad():
            return self.model.encode_document(text, self.tokenizer).squeeze().to("cpu").tolist()


def vec_literal(v):
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def gmm_boundaries(freq):
    x = np.log(np.asarray(freq) + 1).reshape(-1, 1)
    g = GaussianMixture(n_components=3, random_state=0, n_init=20).fit(x)
    xs = np.linspace(x.min(), x.max(), 20000).reshape(-1, 1)
    win = g.predict(xs)
    b = [float(np.exp((xs[i][0] + xs[i - 1][0]) / 2) - 1) for i in range(1, len(xs)) if win[i] != win[i - 1]]
    means = sorted(float(np.exp(m) - 1) for m in g.means_.ravel())
    return sorted(b), means


def level_gmm(f, b):
    # 1=高頻度, 2=中頻度, 3=低頻度
    if f > b[1]:
        return 1
    if f > b[0]:
        return 2
    return 3


def level_fixed(f):
    return 1 if f >= 10 else (2 if f >= 3 else 3)


def split_list(v):
    return [x for x in str(v).split("|") if x and x != "nan"] if pd.notna(v) else []


def nz(v):
    return None if pd.isna(v) else v


def main():
    cand = pd.read_csv(os.path.join(TERMS, "candidates_all.csv"))
    sel = cand[cand.is_selected].copy()

    b, means = gmm_boundaries(sel.frequency)
    assert len(b) == 2, f"GMM境界が2つになりません: {b}"
    sel["freq_level"] = sel.frequency.apply(lambda f: level_gmm(f, b))
    sel["freq_level_fixed"] = sel.frequency.apply(level_fixed)

    # 分布図（任意）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        plt.hist(np.log(sel.frequency + 1), bins=40, color="#999999")
        for i, v in enumerate(b, 1):
            plt.axvline(np.log(v + 1), color="black", linestyle="--")
            plt.text(np.log(v + 1), plt.ylim()[1] * 0.9, f" boundary{i}: freq={v:.2f}")
        plt.xlabel("log(frequency + 1)")
        plt.ylabel("terms")
        plt.title("Civil Code specialized vocabulary: frequency distribution and GMM boundaries")
        plt.tight_layout()
        plt.savefig(os.path.join(TERMS, "freq_levels_gmm.png"), dpi=120)
    except Exception as e:
        print(f"図の作成をスキップ: {e}")

    sel.to_csv(os.path.join(TERMS, "specialized_vocab.csv"), index=False, encoding="utf-8-sig")

    conn = psycopg2.connect(TARGET)
    cur = conn.cursor()
    # minpo_db 内の自テーブルのみ作り直す（他DBには接続しない）
    cur.execute("TRUNCATE specialized_vocab, term_frequency RESTART IDENTITY;")
    for _, r in cand.iterrows():
        cur.execute("""
            INSERT INTO term_frequency (term, frequency, article_count, methods, n_units, cvalue,
                bccwj_pmw, minpo_pmw, ginza_labels, is_selected, exclude_reason)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);
        """, (r.term, int(r.frequency), int(r.article_count), split_list(r.methods), nz(r.n_units),
              nz(r.cvalue), nz(r.bccwj_pmw), nz(r.minpo_pmw), split_list(r.ginza_labels),
              bool(r.is_selected), nz(r.exclude_reason)))
    conn.commit()

    torch.set_num_threads(16)
    emb = PlamoEmbedder()
    for i, (_, r) in enumerate(sel.iterrows(), start=1):
        cur.execute("""
            INSERT INTO specialized_vocab (term, frequency, article_count, freq_level, freq_level_fixed, methods, embedding)
            VALUES (%s,%s,%s,%s,%s,%s,%s::vector);
        """, (r.term, int(r.frequency), int(r.article_count), int(r.freq_level), int(r.freq_level_fixed),
              split_list(r.methods), vec_literal(emb.encode(r.term))))
        if i % 200 == 0:
            conn.commit()
            print(f"専門語彙 {i}/{len(sel)}", flush=True)

    info = {
        "freq_level_method": "GMM(3成分, log(freq+1), n_init=20, random_state=0)",
        "freq_level_boundaries": [round(x, 3) for x in b],
        "freq_level_rule": f"1=高頻度(freq>{b[1]:.2f}), 2=中頻度({b[0]:.2f}<freq<={b[1]:.2f}), 3=低頻度(freq<={b[0]:.2f})",
        "freq_level_component_means": [round(x, 2) for x in means],
        "freq_level_fixed_rule": "1: freq>=10, 2: freq>=3, 3: それ以外（既存 technical_terms と同じ）",
        "term_frequency_definition": "本則の本文＋条見出しで、Sudachi Cモードの語境界に一致する出現回数",
    }
    for k, v in info.items():
        cur.execute("INSERT INTO meta (key, value) VALUES (%s,%s) ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value;",
                    (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
    conn.commit()
    conn.close()

    counts = sel.freq_level.value_counts().sort_index().to_dict()
    counts_fixed = sel.freq_level_fixed.value_counts().sort_index().to_dict()
    summary = {**info, "selected": len(sel), "candidates": len(cand),
               "level_counts": {int(k): int(v) for k, v in counts.items()},
               "level_counts_fixed": {int(k): int(v) for k, v in counts_fixed.items()}}
    json.dump(summary, open(os.path.join(TERMS, "vocab_levels.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
