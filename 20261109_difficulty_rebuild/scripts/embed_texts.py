# 文の埋め込み（PLaMo、システムと同じ）。キャッシュ out/emb_cache.json を使う
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "emb_cache.npz")
_e = None
def embed(texts):
    global _e
    cache = dict(np.load(CACHE, allow_pickle=True)["d"].item()) if os.path.exists(CACHE) else {}
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if todo:
        if _e is None:
            from embedding_utils import PlamoEmbedder
            torch.set_num_threads(24); _e = PlamoEmbedder()
        for t in todo: cache[t] = np.array(_e.encode(t), dtype=np.float32)
        np.savez(CACHE, d=np.array(cache, dtype=object))
    return np.array([cache[t] for t in texts])
def embedder():
    global _e
    if _e is None:
        from embedding_utils import PlamoEmbedder
        torch.set_num_threads(24); _e = PlamoEmbedder()
    return _e
