# tt_models.py
# 埋め込み（PLaMo）・検索（traffic_test_db）・LLM の呼び出し。Test_system のコードは使わない（このフォルダだけで動く）
#   埋め込み : pfnet/plamo-embedding-1b の encode_document（traffic_test_db を作ったときと同じ）
#   検索     : traffic_test_db（scripts/03_build_db.py で作った DB）をコサイン類似度で引き、前後のチャンクも足す
#   LLM      : traffic_test/apikey.txt の URL（OpenAI 互換の /chat/completions）
import os
import pathlib
import time
from urllib.parse import urlsplit, urlunsplit

import requests
from dotenv import dotenv_values

APP = pathlib.Path(__file__).resolve().parent
LLM_MAIN = APP.parent.parent
ENV = dotenv_values(LLM_MAIN / ".env")


def env(key, default=None):
    return os.getenv(key) or ENV.get(key) or default


# ---------- 埋め込み ----------
class PlamoEmbedder:
    def __init__(self, threads: int = 8):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True)
        self.model = AutoModel.from_pretrained("pfnet/plamo-embedding-1b", trust_remote_code=True).to("cpu")

    def encode(self, text: str) -> list[float]:
        with self._torch.no_grad():
            return self.model.encode_document(text, self.tokenizer).squeeze().to("cpu").tolist()


class FakeEmbedder:
    """動作確認用（TT_FAKE_MODELS=1）。文字の出現から作る決まった値のベクトル"""

    def encode(self, text: str) -> list[float]:
        import hashlib
        v = [0.0] * 2048
        for ch in text:
            v[int(hashlib.md5(ch.encode()).hexdigest(), 16) % 2048] += 1.0
        v[0] += 1e-3
        return v


# ---------- 検索 ----------
class Retriever:
    def __init__(self, db_name: str, embedder, top_k=5, min_sim=0.5, neighbors=1):
        base = env("PGVECTOR_CONNECTION_STRING").rsplit("/", 1)[0]
        self.url = f"{base}/{db_name}"
        self.embedder, self.top_k, self.min_sim, self.neighbors = embedder, top_k, min_sim, neighbors

    def _connect(self):
        import psycopg2
        return psycopg2.connect(self.url)

    def search(self, query: str, vec=None) -> dict:
        vec = vec if vec is not None else self.embedder.encode(query)
        s = str(list(vec))
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute("""
                SELECT d.id, d.metadata_id, 1 - (d.embedding <=> %s::vector) AS sim
                FROM documents d ORDER BY d.embedding <=> %s::vector LIMIT %s""", (s, s, self.top_k))
            hits = [(i, m, float(sim)) for i, m, sim in cur.fetchall()]
            used = [h for h in hits if h[2] >= self.min_sim]
            ids = set()
            for i, m, _ in used:
                ids.update(range(i - self.neighbors, i + self.neighbors + 1))
            rows = []
            if ids:
                cur.execute("""
                    SELECT d.id, d.metadata_id, d.content, m.title, m.pdf_name
                    FROM documents d JOIN metadata m ON m.id = d.metadata_id
                    WHERE d.id = ANY(%s) ORDER BY d.metadata_id, d.id""", (sorted(ids),))
                rows = cur.fetchall()
            cur.close()
        finally:
            conn.close()
        same_paper = {i: m for i, m, _ in used}
        # 前後のチャンクは、もとのチャンクと同じ論文のものだけ使う
        keep = {i for i, m, *_ in rows if any(abs(i - j) <= self.neighbors and m == mj for j, mj in same_paper.items())}
        papers = {}
        for i, m, content, title, pdf in rows:
            if i in keep:
                papers.setdefault(m, {"title": title, "pdf_name": pdf, "chunks": []})["chunks"].append({"id": i, "text": content})
        return {"hits": [{"id": i, "metadata_id": m, "similarity": round(sim, 4), "used": sim >= self.min_sim} for i, m, sim in hits],
                "papers": list(papers.values()), "top_similarity": round(hits[0][2], 4) if hits else 0.0}


# ---------- LLM ----------
class LLM:
    def __init__(self, model: str, temperature: float, max_tokens: int, fake: bool = False):
        self.model, self.temperature, self.max_tokens, self.fake = model, temperature, max_tokens, fake
        self.headers = {"Content-Type": "application/json"}
        url_file = APP.parent / "apikey.txt"
        file_url = url_file.read_text(encoding="utf-8-sig").strip() if url_file.is_file() else ""
        base_url = os.getenv("TT_LLM_BASE_URL") or file_url
        api_key = os.getenv("TT_LLM_API_KEY")
        if not base_url:
            base_url = env("LOCAL_LLM_BASE_URL", "")
            api_key = api_key or env("LOCAL_LLM_API_KEY")
        url = urlsplit(base_url)
        path = url.path.rstrip("/") or "/v1"
        if not path.endswith("/chat/completions"):
            path += "/chat/completions"
        if not fake and (url.scheme not in {"http", "https"} or not url.hostname):
            raise ValueError("LLM の接続先に有効な HTTP(S) URL を設定してください")
        self.url = urlunsplit(url._replace(path=path))
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def chat(self, messages: list[dict]) -> str:
        if self.fake:
            return "（動作確認用の返事です。TT_FAKE_LLM=1 のときは LLM を呼びません）"
        last = None
        for attempt in range(2):  # 一時的なエラーは 1 回だけ送り直す
            try:
                r = requests.post(self.url, headers=self.headers, timeout=180, json={
                    "model": self.model, "messages": messages, "temperature": self.temperature,
                    "max_tokens": self.max_tokens, "reasoning_effort": "low", "stream": False})
                r.raise_for_status()
                text = (r.json()["choices"][0]["message"]["content"] or "").strip()
                if text:
                    return text
                last = RuntimeError("空の応答")
            except (requests.RequestException, KeyError, ValueError) as e:
                last = e
            time.sleep(2)
        raise RuntimeError(f"LLM の呼び出しに失敗しました: {last}")
