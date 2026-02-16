from embedding_utils import PlamoEmbedder
import numpy as np

_embedder = PlamoEmbedder()

def cosine_similarity(a: str, b: str) -> float:
    vecs = _embedder.encode([a, b])
    v1, v2 = vecs[0], vecs[1]
    cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return round(cosine, 3)
