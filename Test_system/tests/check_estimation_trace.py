# 推定の過程の記録（estimation_trace.py）が、既存の specialized_utils.py / main_level_2.py と同じ値になるかの確認
# 実 DB と埋め込みモデルを使うため手動で実行する： ../rakuten-env/bin/python tests/check_estimation_trace.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
os.chdir(os.path.abspath(os.path.join(HERE, "..", "..")))
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env", override=True)

import contextlib, io  # noqa: E401,E402
import specialized_utils as su  # noqa: E402
import estimation_trace as et  # noqa: E402
from embedding_utils import PlamoEmbedder  # noqa: E402

QUERIES = ["こんにちは", "電車ってどうやって止まるの？", "移動閉そくと固定閉そくの違いは何ですか？",
           "CBTCにおける無線式列車制御の遅延が運転時隔に及ぼす影響を定量的に評価した研究はありますか？",
           "CNNと3D-CNNは何が違うのですか？", "遺伝的アルゴリズムで信号機のオフセットを最適化する方法を教えて",
           "NIRSで前頭前野の血流を測るときの姿勢変動の影響は？", "それらが解決できるとどのようないいことがあるのでしょうか？",
           "踏切制御子の方向検知とは", "深層学習による赤信号待ち車両の滞留長予測の精度は？"]

emb = PlamoEmbedder()
base = os.environ["PGVECTOR_CONNECTION_STRING"].rsplit("/", 1)[0] + "/ragdb"
ng = 0
for q in QUERIES:
    terms = su.extract_named_entities(q)
    with contextlib.redirect_stdout(io.StringIO()):
        original = su.get_specialized_difficulty_for_terms(terms, emb)
    tr = et.specialized_trace(terms, emb)
    ext = et.term_extraction_trace(q)
    st = et.sentence_trace(q, emb, base)
    ok = original == tr["score"] and ext["terms"] == terms
    ng += not ok
    print(f"{'OK' if ok else 'NG'}  {q[:30]:<30} 専門語彙 元={original} 記録={tr['score']}  文章={st['score']:.2f}  語={terms}")
    for r in tr["terms"]:
        print(f"      {r['term']}: {r['note']}")
print("不一致", ng, "件")
