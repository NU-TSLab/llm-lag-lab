from usage import *
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter as col
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.page import PageMargins
import math
book=Workbook()
index=book.active
index.title='最初に'
nav=[]
navy='153753';teal='006A65';orange='945605';blue='1F5C91'
def bg(clr):return PatternFill('solid',fgColor=clr)
def textcell(sh,i,j,s,color=navy,back='FFFFFF',bold=False,size=10,align='left'):
    c=sh.cell(i,j,s)
    if isinstance(s,str):c.data_type='s'
    c.font=Font(name='Yu Gothic',size=size,bold=bold,color=color)
    c.fill=bg(back)
    c.alignment=Alignment(horizontal=align,vertical='center',wrap_text=True)
    return c
def header(sh,i,j,n,s,h,fg,bg,sz):
    sh.merge_cells(start_row=i,start_column=j,end_row=i,end_column=n)
    sh.row_dimensions[i].height=h
    return textcell(sh,i,j,s,fg,bg,True,sz)
def setup(sh):
    sh.sheet_view.showGridLines=False
    sh.sheet_view.zoomScale=85
    sh.sheet_properties.pageSetUpPr.fitToPage=True
    sh.page_setup.orientation='landscape';sh.page_setup.paperSize=sh.PAPERSIZE_A3
    sh.page_setup.fitToWidth=1;sh.page_setup.fitToHeight=0
    sh.page_margins=PageMargins(left=.3,right=.3,top=.45,bottom=.45,header=.2,footer=.2)
def block(name,note,rows,order=None,tone=teal,freeze='B5'):
    nav.append((name,note))
    sh=book.create_sheet(name);setup(sh)
    sh.sheet_properties.tabColor=tone
    keys=order or list(rows[0])
    widths={'辞書語':28,'区分':22,'類似採用の元候補':48,'登録元PDF番号':34,'候補':35,'最終扱い':21,'回答区分':28,'確認':23,'英語の検索表記':30,'タイトル':60,'登録語':65,'本文の概念表記':50,'確認対象':28,'分類':36,'別名':35,'専用DB登録語':30,'直近DB登録語':30,'該当する日本語':67,'語':22,'日本語':23,'ID':11,'設問':9,'対象':11,'参照先':10,'照合':10,'PDF':11,'言語':10,'順位':9,'難易度':10,'辞書ID':10,'単独候補順位':16,'例':48,'候補語':32,'語彙DBの語':30,'採用区分':19}
    for j,k in enumerate(keys,1):sh.column_dimensions[col(j)].width=widths.get(k,28 if '番号' in k else 14)
    header(sh,1,1,len(keys),f'   {name}　｜　{len(rows):,} 行',32,'FFFFFF',tone,15)
    header(sh,2,1,len(keys),note,36,navy,'EAF2F7',11)
    sh.row_dimensions[3].height=5;sh.row_dimensions[4].height=38
    for j,k in enumerate(keys,1):textcell(sh,4,j,k,'FFFFFF',navy,True,10,'center')
    for i,r in enumerate(rows,5):
        h=1
        for j,k in enumerate(keys,1):
            z=r[k]
            c=navy;b='F0F5F8' if i%2==0 else 'FFFFFF'
            if k=='区分':
                c,b={'1':(teal,'D6F3EC'),'2':(blue,'E1EFFE'),'3':(orange,'FFF0D0'),'4':('526274','EDF0F6')}[z[0]]
            elif k=='最終扱い' and z=='採用':b='D6F3EC'
            elif k=='確認' and '不一致' in z:c,b=orange,'FFF0D0'
            elif k=='専用DB日本語' and z=='なし':c,b=orange,'FFF0D0'
            textcell(sh,i,j,z,c,b,k in ['辞書語','日本語','区分','確認対象','採用回答数'],align='left' if widths.get(k,0)>15 or '番号' in k else 'center')
            h=max(h,sum(math.ceil(sum(1 if ord(m)<128 else 2 for m in line)/(sh.column_dimensions[col(j)].width*.87)) for line in str(z).splitlines()))
        sh.row_dimensions[i].height=min(350,10+h*16)
    sh.auto_filter.ref=f'A4:{col(len(keys))}{4+len(rows)}'
    sh.print_title_rows='1:4';sh.freeze_panes=freeze
def read2(stem):
    a=read(H/(stem+'.csv'))
    for r in a:
        for k,z in list(r.items()):
            if k not in ('辞書語','候補','語','日本語','ID','登録語','語彙DBの語','候補語') and re.fullmatch(r'\d+',z) and '番号' not in k:r[k]=int(z)
            if k in ('類似度','語の値','回答難易度','保存値','照合値') and z:r[k]=float(z)
    return a
def main():
    t=read2('専用_全語')
    c=read2('回答別照合')
    d=read2('照合先の明細')
    p=read2('類似で採用された対応')
    miss=[r for r in c if '不一致' in r['確認']]
    b=[r for r in t if r['採用回答数']]
    z=[r for r in t if not r['採用回答数']]
    idx=C.Counter(r['区分'][0] for r in t)
    extra=[r for r in t if r['全34名採用回答数']]
    intro='32名192回答が基準。件数は同じ回答内で同じ辞書語が何度使われても1件。全34名列のみ追加12回答を含む。'
    block('専用｜全458語',intro,t,freeze='C5')
    block('専用｜使った語','完全＝候補と一致。類似＝別の語からの推定で、意味が正しいとは限らない。両方ある語は完全に含む。',b,freeze='C5')
    block('専用｜使わなかった語','32名で正の採用なし。照合のみ＝検索先になったが正の値が残らなかった。照合なし＝検索先にもならなかった。',z,freeze='C5')
    block('専用｜類似照合の組','候補語→実際に正の値が残った辞書語。意図した意味に合うかを点検。例は匿名IDと設問。',[r for r in p if r['参照先']=='専用'])
    block('設問と日英表記','旧版6設問の点検用。日本語は部分一致。英語は単語境界付き。言及の可能性であって、正しい説明を含む保証はない。',read2('設問別_日英用語'),tone=blue)
    block('既存32概念','既存の確認用リストとその別名だけを照合。「未確認」はその表記が見つからなかったという意味。',read2('概念32_登録までの経路'),tone=blue)
    block('上限の影響','同じ39 PDFで上位何語まで登録候補にするかを変更した集計。DBは変更せず、分類精度も未評価。',read2('上位語数と収録範囲'),tone=blue)
    block('PDF別の候補順位','旧版の点検語について、各PDFで日本語表記が見つかったか、独立した候補になったか、何位かを表示。同数は抽出順。',read2('PDF別_設問の日本語候補順位'),tone=blue)
    block('PDF39件','論文以外の資料を含む。タイトルは保存された自動取得値。複数PDFに同じ語があればそれぞれに計上。',read2('PDF39_登録と採用'),tone=blue)
    block('PDF別の上位20語','各PDF内で候補を含むチャンク数順。採用区分は32名での利用。出典の重複があるため、合計は延べ780枠。',read2('PDF別_上位20語'),tone=blue)
    block('直近｜照合があった語','main_level_2の別辞書（ragdb）。再現時に照合があった語のみ。保存値と一致しない回答を含む再現値。全語は別CSV。',[r for r in read2('直近_全語') if r['全34名照合回答数']],tone=orange)
    block('直近｜類似照合の組','直近の再現結果。保存した難易度と異なる回答の件数も確認。',[r for r in p if r['参照先']=='直近'],tone=orange)
    block('回答別の照合状況','各回答の保存値と照合値（専門語彙の難易度）。当時の記録がない場合は再実行であり、同じ数値でも語単位の履歴を保証しない。',c,tone=navy)
    block('全照合の明細','1候補1行。採用＝語に正の値がつき、回答全体の0化を免れたもの。検索先を全て列挙。',d,tone=navy,freeze='E5')
    setup(index)
    index.sheet_properties.tabColor=navy
    for j,w in enumerate([36,18,18,18,18,18,18],1):index.column_dimensions[col(j)].width=w
    header(index,1,1,7,'  ペロブスカイト太陽電池　｜　専門語彙の登録と推定での使用',40,'FFFFFF',navy,17)
    header(index,2,1,7,'  専用辞書 Perovskite_db：458語  ／  32名・192回答。追加2名は「全34名」列にのみ算入。',31,navy,'EAF2F7',12)
    for i,(label,n,note) in enumerate([
        ('完全一致で採用あり',idx['1'],'同じ語が候補として抽出され、正の値が残った。英字の大文字小文字は区別しない。'),
        ('類似検索のみで採用',idx['2'],'候補語から別の辞書語に置換。被験者がこの辞書語を話したとは限らない。'),
        ('照合したが不採用',idx['3'],'一般語や低類似度等。0でも平均の分母に残る場合がある。'),
        ('照合なし',idx['4'],'回答中の文字列として出ていても、抽出や照合が行われなければここに入る。')],4):
        textcell(index,i,1,label,navy,'EAF2F7',True,11)
        textcell(index,i,2,str(n)+' 語','FFFFFF',teal if i<6 else orange,True,13,'center')
        header(index,i,3,7,note,38,navy,'F3F7FA',10)
    header(index,9,1,7,f'  32名で採用 {len(b)} 語・不採用 {len(z)} 語。全34名では採用 {len(extra)} 語。実験外・他版での利用は不明。',31,'FFFFFF',teal,12)
    header(index,10,1,7,'  別辞書に注意：直近のLLM判定は ragdb（67,165語）。専用辞書の集計は旧テキストモデルの入力に対応。',34,orange,'FFF1DE',11)
    header(index,11,1,7,f'  旧28名の専用辞書は当時のログ。ほかは再現。保存情報と一致しない組は計{len(miss)}件（回答×辞書）。各「確認」列に明記。',33,navy,'EAF2F7',11)
    header(index,12,1,7,'  登録頻度＝各PDFで上位20語に入った文書数。難易度＝3件以上は1、2件は2、1件は3。推定時の利用数とは異なる。',32,navy,'EAF2F7',11)
    for i,(name,note) in enumerate(nav,14):
        cell=textcell(index,i,1,name,blue,'EAF2F7',True,11)
        cell.hyperlink=Hyperlink(ref=cell.coordinate,location="'"+name+"'!A1",display=name)
        header(index,i,2,7,note,36,navy,'FAFBFC',10)
    target=H/'専門語彙DB_登録語と推定利用一覧.xlsx'
    with target.open('xb') as out:book.save(out)
    wb=load_workbook(target,read_only=True)
    assert len(wb.worksheets)==15
    assert [row[0] for row in wb.worksheets[1].iter_rows(min_row=5,values_only=True)]==[r['辞書語'] for r in t]
    wb.close()
if __name__=='__main__':main()

