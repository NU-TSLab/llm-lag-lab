import csv, json, re, os, sys, unicodedata as u
from pathlib import Path
import psycopg2
os.umask(0o077)
H=Path(__file__).resolve().parent
root=H.parents[1]
sys.path.insert(0,str(root))
import specialized_utils as su
a=list(map(json.loads,(H/"responses.jsonl").read_text().splitlines()))
assert len(a)==46
check={z["抽出語"]:z for z in csv.DictReader((H/"review.tsv").open(),delimiter="\t")}
def norm(t):return re.sub(r"\s+","",u.normalize("NFKC",t)).casefold()
def vis(t):return t.replace("\r\n","↵").replace("\n","↵").replace("\r","↵")
def save(name,t):
    with (H/(name+".csv")).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=t[0]);w.writeheader();w.writerows(t)
with psycopg2.connect(su.PGVECTOR_CONNECTION_STRING,options="-c default_transaction_read_only=on",connect_timeout=5) as db, db.cursor() as c:
    c.execute("select current_database(),current_setting('transaction_read_only')")
    assert c.fetchone()==('ragdb','on')
    c.execute("select id,metadata_id,content from documents order by id")
    docs={i:(m,norm(text)) for i,m,text in c}
    c.execute("select term from technical_terms")
    terms={norm(t[0]) for t in c}
def found(t):return {m for m,s in docs.values() if norm(t) in s}
def passage(s,t):
    p=s.find(norm(t))
    return s[max(0,p-16):p+len(norm(t))+16] if p>=0 else ""
qs=[];ws=[];ds=[];hs=[]
for r in a:
    f=r['確認語'];i=r['i'];ts=r["trace"]
    base=dict(番号=i,分野=r["分野"],質問=r["質問"],確認語=f)
    yes=lambda t: bool(t['value'] and r['score'])
    marks=[];hits=0;raw=0
    for t in ts:
        x,y=t['candidate'],t['matched_term']
        z=check[x] if t["kind"]=="semantic" else dict(所見="完全一致",理由="文字列が一致。専門性の保証ではない")
        if yes(t):marks.append(z["所見"])
        ws.append(dict(**base,抽出語=x,辞書語=vis(y),照合=t["kind"],類似度=t["similarity"],辞書難易度=t["level"],集約前=t["value"],最終算入=int(yes(t)),**{k:z[k] for k in ("所見","理由")},辞書語がある資料数=len(found(y))))
    for k,d in enumerate(r["top"],1):
        m,s=docs[d["id"]];assert m==d["doc"]
        ok=d["similarity"]>=.6
        v=passage(s,f)
        hits+=int(bool(ok and v));raw+=int(ok)
        ds.append(dict(**base,順位=k,基準通過=int(ok),類似度=d["similarity"],資料ID=m,区間ID=d["id"],論文名=d["title"],確認語を含む=int(bool(v)),前後抜粋_正規化=v))
    qs.append(dict(**base,由来=r["種別"],登録=int(bool(r["db"])),表記正規化登録=int(norm(f) in terms),抽出語=" / ".join(r["words"]),確認語完全採用=int(any(t["candidate"]==f and t["kind"]=="exact" and yes(t) for t in ts)),専門語彙難易度=r["score"],非ゼロ=int(bool(r["score"])),類似採用=int(any(m!="完全一致" for m in marks)),不適切あり=int("不適切" in marks),関連あり=int("関連" in marks),本文資料数=len(found(f)),検索通過=int(raw>0),上位に確認語=int(hits>0)))
    for p in sorted((root/"used_chunks").glob("*.txt")) if r["種別"]=="過去" else []:
        s=p.read_text(errors="replace")
        g=re.search("^# Query +: (.*)",s,re.M)
        if not g or g[1].strip()!=r['質問']:continue
        cq=re.search("^# Clarified : (.*)",s,re.M)[1] if "20260121_133939" not in p.name else "異常な文字列混入のため非表示"
        first=s.split("--- Top 1 |")[1].split("--- Top 2 |")[0].split("## Final Context")[0]
        assert re.search(r"^metadata_id: (\d+)",s,re.M)[1]==re.search(r"metadata_id=(\d+)",first)[1]
        title=re.search("^title: (.*)",s,re.M)[1]
        ctx=s.split("## Final Context (top + related)")[-1]
        hs.append(dict(**base,ファイル=p.name,検索用質問=cq,第一候補=title,先頭区間確認語=int(norm(f) in norm(first)),参照本文確認語=int(norm(f) in norm(ctx)),参照本文中の照合語=" / ".join(vis(t["matched_term"]) for t in ts if norm(t["matched_term"]) in norm(ctx)),別表記=" / ".join(t for t in ["EEG","NIRS","CNN","感応","追従","画像","脳波"] if norm(t) in norm(ctx))))
for name,rows in [('質問別',qs),('語別',ws),('論文候補',ds),('過去ログ照合',hs)]:save(name,rows)

