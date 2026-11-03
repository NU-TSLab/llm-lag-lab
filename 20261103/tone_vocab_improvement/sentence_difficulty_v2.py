# ▶️ sentence_difficulty_v2.py（2026-11-03）
# - 文章難易度の算出（元方式の再現 + 改善版）
# - 参照文は sentence_difficulty の75文をローカルに写したものを使う（DBは読むだけ）

import numpy as np

from lib import embed, llm_chat, load_reference_sentences

# 文体をそろえるための指示。語彙は変えず、文末と機能語だけを統一する
NORMALIZE_SYSTEM = (
    "あなたは日本語の文体を統一する校正器です。"
    "質問文の内容・語彙・専門用語は一切変えず、文体だけを指定の規則でそろえます。"
)
NORMALIZE_RULES = (
    "次の質問文を、以下の規則で書き換えてください。\n"
    "【規則】\n"
    "1. 文末は「〜ですか？」「〜ますか？」の丁寧な疑問文にする。"
    "依頼形（〜について教えてください／説明してください）も、同じ内容を尋ねる疑問文にする。\n"
    "2. くだけた表現を標準形に戻す：「って」→「は」、「なんで」「どうして」→「なぜ」、"
    "「〜てる」→「〜ている」、「〜ちゃう」→「〜てしまう」、「〜とかある」→「〜はありますか」。\n"
    "3. 名詞・専門用語・数値・固有名詞はそのまま残す。言い換え・補足・省略をしない。\n"
    "4. 動詞・形容詞の語彙は変えない（例：「ゆるめる」を「緩和する」にしない）。"
    "ただし依頼の「教える」「説明する」は規則1のとおり疑問文にしてよい。\n"
    "5. 書き換えた1文だけを出力する。説明や引用符は付けない。\n\n"
    "【質問文】\n"
)


def normalize_style(text):
    out = llm_chat(NORMALIZE_RULES + text, system=NORMALIZE_SYSTEM, max_tokens=400,
                   cache_name="normalize")
    out = out.strip().splitlines()[0].strip().strip("「」\"")
    return out or text


class SentenceDifficulty:
    """
    k: 参照する近傍数 / weighted: 類似度で重み付け / normalize: 入力と参照文の文体をそろえる
    元方式は k=5, weighted=False, normalize=False（DBの vector <-> 検索と同じL2距離順）
    """

    def __init__(self, k=5, weighted=False, normalize=False):
        self.k, self.weighted, self.normalize = k, weighted, normalize
        refs = load_reference_sentences()
        self.labels = np.array([r["difficulty"] for r in refs], dtype=float)
        self.ref_texts = [r["text"] for r in refs]
        if normalize:
            self.ref_used = [normalize_style(t) for t in self.ref_texts]
            self.ref_vecs = np.array([embed(t) for t in self.ref_used], dtype=float)
        else:
            self.ref_used = self.ref_texts
            self.ref_vecs = np.array([r["vector"] for r in refs], dtype=float)

    def score(self, text):
        used = normalize_style(text) if self.normalize else text
        q = np.array(embed(used), dtype=float)
        d = np.linalg.norm(self.ref_vecs - q, axis=1)          # DBの <-> と同じL2距離
        idx = np.argsort(d, kind="stable")[: self.k]
        sims = self.ref_vecs[idx] @ q / (np.linalg.norm(self.ref_vecs[idx], axis=1) * np.linalg.norm(q))
        if self.weighted:
            w = np.clip(sims, 1e-6, None)
            val = float((w * self.labels[idx]).sum() / w.sum())
        else:
            val = float(self.labels[idx].mean())
        neighbors = [(int(i) + 1, self.ref_used[i], int(self.labels[i]), round(float(s), 3))
                     for i, s in zip(idx, sims)]
        return val, used, neighbors
