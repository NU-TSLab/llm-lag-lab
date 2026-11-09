# jReadability（Lee & Hasebe の式）で判定値と3段階（初級=1・中級=2・上級=3）を返す
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pylib"))
import unidic_lite
from fugashi import Tagger
from jreadability import compute_readability
TAGGER = Tagger(f'-d "{unidic_lite.DICDIR}"')
BANDS = [(5.5, "初級前半"), (4.5, "初級後半"), (3.5, "中級前半"), (2.5, "中級後半"), (1.5, "上級前半"), (-99, "上級後半")]
def score(text: str) -> float:
    return round(compute_readability(text, TAGGER), 3)
def band(x: float) -> str:
    return next(b for t, b in BANDS if x >= t)
def level(x: float) -> int:
    return 1 if x >= 4.5 else (2 if x >= 2.5 else 3)
def margin(x: float) -> float:
    """3段階の境界（4.5・2.5）からの距離"""
    return round(min(abs(x - 4.5), abs(x - 2.5)), 3)
