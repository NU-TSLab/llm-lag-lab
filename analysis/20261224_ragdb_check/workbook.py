from pathlib import Path
import os,csv,collections
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
os.umask(0o077)
H=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((H/(n+".csv")).open(encoding="utf-8-sig")))
q=read("質問別")[:40];w=read("語別");d=read("論文候補");h=read("過去ログ照合")
assert len(w)==sum(len(r["抽出語"].split(" / ")) for r in read("質問別")) and len(d)==138
book=Workbook();book.remove(book.active)
def sheet(title,rows):
    s=book.create_sheet(title);s.freeze_panes="C2"
    s.append(list(rows[0]))
    for r in rows:
        v=[]
        for k,a in r.items():
            if k in "番号 登録 表記正規化登録 確認語完全採用 専門語彙難易度 非ゼロ 類似採用 不適切あり 関連あり 本文資料数 検索通過 上位に確認語 類似度 辞書難易度 集約前 最終算入 辞書語がある資料数 順位 基準通過 資料ID 区間ID 確認語を含む 先頭区間確認語 参照本文確認語".split() and a!="":a=round(float(a),5)
            v.append(a)
        s.append(v)
    s.auto_filter.ref=s.dimensions
    for j,k in enumerate(rows[0],1):
        s.column_dimensions[get_column_letter(j)].width= max(12,2*len(k)+6,{"質問":48,"検索用質問":62,"理由":39,"第一候補":52,"論文名":56,"辞書語":28,"抽出語":32,"確認語":22,"ファイル":36,"前後抜粋_正規化":45,"項目":25,"説明":95}.get(k,0))
    for i,row in enumerate(s.rows,1):
        s.row_dimensions[i].height=30 if i==1 else 75 if title=="過去ログ照合" else 48
        for c in row:
            c.font=Font(name="Yu Gothic",size=10,bold=i==1,color="FFFFFF" if i==1 else "223753")
            c.alignment=Alignment(vertical="center",wrap_text=True)
            c.fill=PatternFill("solid",fgColor="174462" if i==1 else "FFD9C8" if c.value=="不適切" or (s.cell(1,c.column).value=="不適切あり" and c.value==1) else "EBF5F7" if i%2==0 else "FFFFFF")
keys="登録 確認語完全採用 非ゼロ 類似採用 不適切あり 検索通過 上位に確認語".split()
summary=[]
for name in ["鉄道","交通","画像","脳波","計"]:
    rows=[r for r in q if r["分野"]==name or name=="計"]
    summary.append(dict(分野=name,質問数=len(rows),**{k:sum(int(r[k]) for r in rows) for k in keys}))
assert list(summary[-1].values())[2:]==[16,14,31,16,11,38,21]
sheet("分野別",summary)
sheet("読み方",[dict(項目=k,説明=v) for k,v in [
("対象","1～40番が本試験。41～46番は対照。質問単位で1は該当、0は非該当。各列に重複あり。"),
("確認語完全採用","各問で事前に指定した1語が、抽出・辞書完全一致を経て難易度に入った。別表記・類義語を含めない。"),
("非ゼロ／類似採用","専門語彙難易度が0超／類似語の正の値が最終集計に入った。正しい一致の意味ではない。"),
("不適切あり","文脈違い・壊れた語と判定した類似語が少なくとも1つ最終算入。語別の理由を参照。独立した複数人評価ではない。"),
("検索通過／上位に確認語","元質問でragdb本文を直接検索した上位3件に類似度0.6以上がある／その中に確認語が文字列としてある。"),
("論文候補","NFKC・空白除去・英字小文字化した部分一致。閾値未満も表示。引用の正しさを保証しない。"),
("過去ログ照合","過去の検索用の言い換えと回答前の参照本文。最終生成文ではない。辞書語の改行は↵。")]])
for name in ["質問別","語別","論文候補","過去ログ照合"]:sheet(name,read(name))
with (H/"ragdb_質問別の検証.xlsx").open("xb") as f:book.save(f)

