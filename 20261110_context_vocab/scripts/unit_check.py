# estimation_context.apply の確認（LLM は使わない。専門語彙の値だけ）
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
from embedding_utils import PlamoEmbedder
import estimation_v2 as ev, estimation_context as ec
V = ev.VocabScorer(PlamoEmbedder())
R1 = "遺伝的アルゴリズムを用いた交通制御や、深層学習によって滞留時間を減らす信号制御などを行っています。"
CASES = [
    ("例：応答に出た語の意味を尋ねる", [("user", "交通の研究について教えて"), ("assistant", R1)], "遺伝的アルゴリズムとは何ですか？"),
    ("応答に出た語＋新しい語", [("user", "交通の研究について教えて"), ("assistant", R1)], "遺伝的アルゴリズムの交叉率はどう設定しましたか？"),
    ("応答に出ていない語の意味を尋ねる（初めての質問）", [], "オフセットとは何ですか？"),
    ("応答に出ていない語を自分から使う", [("user", "交通の研究について教えて"), ("assistant", R1)], "オフセットの最適化にはどの手法を使いましたか？"),
    ("自分が前に使った語（応答には出ていない）", [("user", "オフセットの最適化について教えて"), ("assistant", "信号のタイミングのずれを調整して、車が止まらずに進めるようにする研究です。")],
     "オフセットの探索範囲はどれくらいですか？"),
    ("履歴なし（/estimate の後からの推定）", None, "遺伝的アルゴリズムとは何ですか？"),
]
for name, hist, q in CASES:
    h = None if hist is None else [{"role": r, "content": c} for r, c in hist] + [{"role": "user", "content": q}]
    _, sp = V.trace(q)
    out = ec.apply(sp, q, h)
    print(f"■ {name}\n  質問：{q}\n  語：{[(t['term'], t.get('value')) for t in sp['terms']]}\n"
          f"  専門語彙 {sp['score']} → {out['score']}  除いた語 {out['context']['excluded']}  意味を尋ねる語 {out['context']['asked_term']}")
