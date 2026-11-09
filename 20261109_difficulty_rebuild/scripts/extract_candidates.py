# 論文32本（ragdb.documents、読むだけ）から専門用語の候補を取り出し、出現回数・出現論文数・BCCWJ の頻度を付ける
import sys, os, json, re, collections as C, psycopg2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import specialized_utils as su
cur = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING).cursor()
cur.execute("select d.content, m.pdf_name from documents d join metadata m on m.id = d.metadata_id order by d.id")
docs = cur.fetchall()
bccwj = common.load_bccwj()
freq, pdfs, unk, single_parts = C.Counter(), C.defaultdict(set), C.Counter(), {}
for content, pdf in docs:
    for line in re.split(r"[\n\r]+", content):          # 改行をまたいだ語はつくらない（PDF の改行で切れた語の対策）
        _, _, subs = common.noun_spans(line)
        for sp in subs:
            s = "".join(t.surface for t in sp)
            if any(t.is_unk for t in sp): unk[s] += 1
            freq[s] += 1; pdfs[s].add(pdf)
            if len(sp) == 1: single_parts[s] = common.lemma(sp[0])
rows = []
for s, n in freq.items():
    s2 = common.norm(s)
    if len(s2) < 2 or len(s2) > 20: continue
    if re.search(r"\s", s2): continue
    if re.search(r"[0-9０-９]", s2): continue                     # 数値・図表番号
    if re.fullmatch(r"[ぁ-ん・ー]+", s2): continue                  # ひらがなだけ
    if re.search(r"[^\wぁ-んァ-ヶー・一-龥]", s2): continue          # 記号
    # BCCWJ は表記そのもので引く（UniDic の見出し語で引くと「交叉」が「交差」の頻度になるため）
    p, band = bccwj.get(s2, (0.0, None))
    rows.append({"term": s2, "freq": n, "n_pdfs": len(pdfs[s]), "has_unknown_token": unk[s] > 0,
                 "bccwj_pmw": p, "bccwj_band": band})
rows.sort(key=lambda r: -r["freq"])
json.dump(rows, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("候補", len(rows), " 2回以上", sum(r["freq"] >= 2 for r in rows), " 未知語を含む", sum(r["has_unknown_token"] for r in rows))
for w in ["交通","オフセット","信号機","遺伝的アルゴリズム","突然変異","個体群","需要率","車群","平均旅行時間","DQN","GA","スプリット","現示","滞留長","研究","研サ究"]:
    print(w, next(({k: r[k] for k in ("freq","n_pdfs","bccwj_band")} for r in rows if r["term"] == w), "なし"))
