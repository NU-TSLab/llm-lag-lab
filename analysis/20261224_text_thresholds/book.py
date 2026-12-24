from search import *
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.dimensions import ColumnDimension
book=Workbook();book.remove(book.active)
def tab(sheet,table,notes=False):
    ws=book.create_sheet(sheet);ws.freeze_panes="B2"
    ws.append(list(table.columns))
    for row in table.itertuples(index=False,name=None):ws.append([None if pd.isna(v) else v for v in row])
    ws.auto_filter.ref=ws.dimensions
    for i,title in enumerate(table.columns,1):
        wd={'方式':36,'比較元':24,'比較先':33,'各回答':20,'閾値':30,'設定':32,'加重点1':47,'加重点2':47,'項目':25,'説明':100}.get(title,max(12,len(title)*2+4))
        ws.column_dimensions[get_column_letter(i)].width=wd
    for i,row in enumerate(ws.rows,1):
        ws.row_dimensions[i].height=52 if notes else 30 if i==1 else 22
        for j,c in enumerate(row):
            h=table.columns[j]
            c.font=Font(name='Yu Gothic',size=10,bold=i==1 or j==0,color='FFFFFF' if i==1 else '143959')
            c.fill=PatternFill('solid',fgColor='143959' if i==1 else 'CAEFE7' if (h=='従来比' and c.value=='改善') or (h in ['正解率','正解','低→低','中→中','高→高'] and sheet=='精度と混同行列') else 'FFE4D5' if c.value=='悪化' or (h=='両方式で同時正解なし' and c.value) else 'F0F6FA' if i%2==0 else 'FFFFFF')
            c.alignment=Alignment(vertical='center',wrap_text=notes)
            if i>1 and h in ['正解率','正解率差','下限','上限']:c.number_format='0.0%'
            if i>1 and h in ['正確McNemar未補正','MacroF1']:c.number_format='0.0000'
notes=[
('対象','32名×6回答。筆記36点未満＝低、36点以上56点未満＝中、56点以上＝高。回答ごとに判定して人ごとに最多票を選ぶ。最多票が同票なら中。'),
('閾値の順番','4つ：低の文章上限／低の語彙上限／高の文章境界（超）／高の語彙下限（以上）。低は両方、高はどちらか。2つ：6対4の加重点の中下限／高下限。'),
('従来LLMとLLM条件1','従来は保存済み192件。今回の条件1は同じ指示だが95種類の入力を各1回判定し、重複には同じ票を割当。条件2～9は個別閾値だけを変更。'),
('式とLLM','式はLLMを使わず適用。LLM・○○式の閾値は式で選んだ数値をプロンプトに入れた場合。元のプロンプトでは個別ルールと加重平均ルールを同時に指示。'),
('全体選択とLOPO','全体選択は32名の結果を見て選んだ探索値。LOPOは評価者本人を除く31名だけで毎回選択。設定選択の評価なので、同じ閾値を固定した成績ではない。'),
('列の意味','低・中・高は各クラスの正解人数、矢印の左が筆記で右が推定。低票などは192回答の判定数。各回答欄はq1からq6の順。'),
('対応比較','同一被験者の固定予測の比較。95%区間は32名のペアを復元抽出した1万回の分位点。推定手順の選び直しやLLMの揺れは含まない。pは多重比較未補正。'),
('2人の同時正解','筆記のクラスが異なる各2名について、同じ閾値で両者が正解する条件の数。個別式と平均式の数式で点検。ペアは人が重複するため独立標本ではない。')]
if (H/'未取得2入力の感度点検.csv').exists():
    notes.append(('条件6と7','各条件で1種類ずつ応答未取得のため、実測結果と分離。未取得を低・中・高と仮定した9通りで、9条件から選ばれる閾値と評価結果は不変。選択された票に欠損なし。'))
    tab('読み方',pd.DataFrame(notes,columns=['項目','説明']),True)
    tab('未取得の感度点検',pd.read_csv(H/'未取得2入力の感度点検.csv'))
else:
    tab('読み方',pd.DataFrame(notes,columns=['項目','説明']),True)
for title,fn in [('精度と混同行列','方式別精度と混同行列'),('LOPO比較','対応比較'),('被験者別','被験者別の判定'),('選択した値','選択記録'),('回答票の内訳','得点帯別の回答票'),('回答別の難易度','各人の6回答の加重点'),('2人の同時正解','得点帯の異なる2人の同時正解'),('個別式の同率候補','4閾値_同率最高'),('平均式の同率候補','2閾値_同率最高')]:
    tab(title,pd.read_csv(H/(fn+'.csv')))
with (H/'閾値比較.xlsx').open('xb') as f:book.save(f)
w=load_workbook(H/'閾値比較.xlsx',read_only=True)
assert w['被験者別'].max_row==32*(w['精度と混同行列'].max_row-1)+1 and w['精度と混同行列'].max_row>=21
print(w.sheetnames)

