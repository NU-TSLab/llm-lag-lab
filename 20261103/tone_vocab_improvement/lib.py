# ▶️ lib.py（2026-11-03）
# - 口調・専門語彙の改善実験で共通に使う部品
# - 既存DBは読み取り専用で接続する（default_transaction_read_only=on）
# - 既存ファイルは import して呼ぶだけで、変更しない

import os
import sys
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import psycopg2

BASE = Path("/home/ts-lab/LLM/LLM_Main")
WD = BASE / "20261103" / "tone_vocab_improvement"
CACHE = WD / "cache"
sys.path.insert(0, str(BASE))

# ~/.bashrc の spark-8ec7.local は名前解決できないため .env の接続先を使う
from dotenv import load_dotenv
os.environ.pop("LOCAL_LLM_BASE_URL", None)
load_dotenv(BASE / ".env", override=True)

DSN = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb"
MODEL = "openai/gpt-oss-120b"


def connect_ro():
    """読み取り専用の接続。INSERT/UPDATE/CREATE はDB側でエラーになる。"""
    return psycopg2.connect(DSN, options="-c default_transaction_read_only=on")


def vec_literal(v):
    return "[" + ",".join(f"{float(x):.7f}" for x in v) + "]"


def cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ------------------------------------------------------------
# キャッシュ（埋め込み・LLM出力を固定して再実行で同じ結果にする）
# ------------------------------------------------------------
class JsonCache:
    def __init__(self, name):
        self.path = CACHE / f"{name}.json"
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), "utf-8")


_embedder = None
_emb_cache = None


def embed(text):
    global _embedder, _emb_cache
    if _emb_cache is None:
        _emb_cache = JsonCache("embeddings")
    hit = _emb_cache.get(text)
    if hit is not None:
        return hit
    if _embedder is None:
        from embedding_utils import PlamoEmbedder
        _embedder = PlamoEmbedder()
    v = _embedder.encode(text)
    _emb_cache.set(text, v)
    return v


_llm = None


def llm_chat(prompt, system=None, max_tokens=512, cache_name="llm"):
    """温度0で呼び出し、出力をキャッシュする。"""
    global _llm
    cache = JsonCache(cache_name)
    key = (system or "") + "\n<<>>\n" + prompt
    hit = cache.get(key)
    if hit is not None:
        return hit
    if _llm is None:
        from openwebui_client import OpenWebUIClient
        _llm = OpenWebUIClient()
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    out = _llm.chat_completion(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=0.0)
    cache.set(key, out)
    return out


# ------------------------------------------------------------
# 評価用の例文と参照文
# ------------------------------------------------------------
def load_cases():
    import csv
    with open(WD / "cases.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_reference_sentences():
    """sentence_difficulty（75文）を読み取り、ローカルに保存して以後はそれを使う。"""
    snap = CACHE / "sentence_difficulty_snapshot.json"
    if snap.exists():
        return json.loads(snap.read_text("utf-8"))
    conn = connect_ro()
    cur = conn.cursor()
    cur.execute("SELECT id, text, difficulty, vector FROM sentence_difficulty ORDER BY id")
    rows = []
    for i, t, d, v in cur.fetchall():
        if isinstance(v, str):
            v = [float(x) for x in v.strip("[]").split(",")]
        rows.append({"id": i, "text": t, "difficulty": d, "vector": list(map(float, v))})
    conn.close()
    snap.write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    return rows


# ------------------------------------------------------------
# 最終判定（Python側で決定的に計算）
# プロンプトの「6:4で加重平均し、0~1なら低、1~2なら中、2~3なら高」をそのまま実装
# ------------------------------------------------------------
def rule_level(sent_score, vocab_score):
    s = 0.6 * sent_score + 0.4 * vocab_score
    if s < 1.0:
        return "低", s
    if s < 2.0:
        return "中", s
    return "高", s


def nfkc(t):
    return unicodedata.normalize("NFKC", t).strip()
