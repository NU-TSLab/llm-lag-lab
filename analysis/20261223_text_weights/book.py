"""Format existing outputs as one local workbook. Run after texts.py."""
from results import *
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import CellIsRule
from openpyxl.worksheet.page import PageMargins
wb=Workbook()
wb.remove(wb.active)
def fill(col):return PatternFill("solid",fgColor=col)
def format_sheet(title,desc,table,widths,pinned="B5",highlight=None):
    sh=wb.create_sheet(title)
    sh.sheet_view.showGridLines=False
    sh.sheet_view.zoomScale=85
    sh.sheet_properties.pageSetUpPr.fitToPage=True
    sh.page_setup.orientation='landscape'
    sh.page_setup.paperSize=sh.PAPERSIZE_A3
    sh.page_setup.fitToWidth=1
    sh.page_setup.fitToHeight=0
    sh.print_title_rows='1:4'
    sh.page_margins=PageMargins(left=.35,right=.35,top=.48,bottom=.48,header=.2,footer=.2)
    for j,width in enumerate(widths,1):sh.column_dimensions[get_column_letter(j)].width=width
    for row,t in enumerate([title,desc],1):
        sh.merge_cells(start_row=row,start_column=1,end_row=row,end_column=len(widths))
        c=sh.cell(row,1,t)
        c.font=Font(name='Yu Gothic',size=15 if row==1 else 11,bold=row==1,color='163955')
        c.alignment=Alignment(vertical='center',wrap_text=True)
        sh.row_dimensions[row].height=30 if row==1 else 38
    sh.row_dimensions[3].height=5
    sh.row_dimensions[4].height=39
    assert len(widths)==len(table.columns)
    for j,h in enumerate(table.columns,1):
        c=sh.cell(4,j,h)
        c.fill=fill("20486B")
        c.font=Font(name='Yu Gothic',bold=True,color="FFFFFF",size=10)
        c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    for k,row in enumerate(table.itertuples(index=False,name=None),5):
        lines=1
        for j,val in enumerate(row,1):
            col=table.columns[j-1]
            c=sh.cell(k,j,val)
            if isinstance(val,str):c.data_type='s'
            c.fill=fill("DBF3E8" if highlight and highlight(row) else ("F0F5F9" if k%2 else "FFFFFF"))
            c.font=Font(name="Yu Gothic",size=10,color='14364D')
            c.alignment=Alignment(horizontal='left' if col=='本文' else 'center',vertical='center',wrap_text=True)
            if col=='本文':
                lines=max(1,sum(1+int(len(vv)*2.3/widths[j-1]) for vv in val.splitlines()))
            if col=='正解率':c.number_format='0.0%'
            if col=='MacroF1':c.number_format='0.000'
        sh.row_dimensions[k].height=min(405,13+lines*17)
    sh.freeze_panes=pinned
    sh.auto_filter.ref=f'A4:{get_column_letter(len(widths))}{len(table)+4}'
    return sh

def read(stem):
    return pd.read_csv(H/(stem+'.csv'),keep_default_na=False)
def export():
    for prefix in ['LLM','数式']:
        r=read(prefix+'_全比率')
        top=r.正解人数.max()
        desc=('LLMでの比率指示。文字起こしや正解は入力していません。' if prefix=='LLM' else '数式での加重平均。1未満が低、2以上が高、それ以外は中。')
        desc+=' 低／中／高は12／9／11名。緑色は最高正解数（同率を含む）。'
        format_sheet(prefix+'｜比率別',desc,r,[15,17,13,12,13,12,12,12,12,12,12],highlight=lambda z:z[2]==top)
        title=prefix+'_最高_誤分類全文'
        t=read(title)
        best_w=int(r.sort_values(['正解人数','MacroF1'],ascending=False).iloc[0,0])
        selected=select({int(w):np.array(['低中高'.index(q) for q in block.判定]) for w,block in read(prefix+'_全員の判定').groupby('文章重み百分率')})
        cols=['被験者','筆記点','正解','最終判定','低中高の票数','設問','回答の判定','同方式の60対40の回答判定','文章難易度','専門語彙難易度']
        widths=[12,10,9,11,14,9,11,17,12,12]
        if prefix=='数式':
            cols+=['数式の加重値'];widths+=[13]
        cols+=['文字起こし','本文'];widths+=[13,77]
        t=t[cols].rename(columns={'同方式の60対40の回答判定':'6:4の回答判定'})
        format_sheet(prefix+'｜誤分類全文',f'文章 {selected}%：専門語彙 {100-selected}%。被験者の筆記区分に対し最終判定を誤った人の全6回答です。回答別の正解ラベルはありません。',t,widths,'B5')
        v=read(prefix+'_全員の判定')
        v=v[v.文章重み百分率==selected].copy()
        v['60:40の判定']=read(prefix+'_全員の判定').query('文章重み百分率==60').判定.to_list()
        v['変化']=['改善' if a==y0 and b!=y0 else '悪化' if b==y0 and a!=y0 else '維持（正）' if a==y0 else '両方誤り' for y0,a,b in zip(v.正解,v.判定,v['60:40の判定'])]
        format_sheet(prefix+'｜32名',f'文章 {selected}%：専門語彙 {100-selected}%。同方式の60：40と比較。各回答の判定は左からq1〜q6。',v,[14,12,11,9,10,10,10,10,19,15,15],'C5')
        cv=read(prefix+'_LOPO')
        format_sheet(prefix+'｜比率選択LOPO','評価する本人以外の31名の正解数で比率を選択。同率はMacro-F1、60%への近さ、最後に文章の比率が小さい順。',cv,[19,16,15,38,16])
    target=H/'テキスト重み比較と誤分類全文.xlsx'
    with target.open('xb') as f:wb.save(f)
    test=load_workbook(target,read_only=True)
    for title in test.sheetnames:
        if title.endswith('誤分類全文'):
            r=read(title.split('｜')[0]+'_最高_誤分類全文')
            assert [row[-1] for row in test[title].iter_rows(min_row=5,values_only=True)]==r.本文.to_list()
    test.close()
if __name__=='__main__':export()

