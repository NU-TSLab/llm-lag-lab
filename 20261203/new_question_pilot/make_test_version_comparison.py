"""Render a slide-ready comparison of the verified old and revised written tests."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'diagnosis'))
from make_weekly_progress_figures import plt, line, rect, INK, MUTED, BLUE, TEAL, LINE, LIGHT, TEAL_BG, WHITE


ROWS = [
    ('設問の構成', '4択25問。用語・数値など18問、\n理由・因果関係7問。',
     '4択25問。口頭に対応する23問は\n基礎8・理解8・応用7。ほか2問。',
     '合計点だけでなく、どの段階で\nつまずいたかを見られる。'),
    ('新しい場面での応用', '知識を初めて見る場面に\n当てはめる問題は0問。',
     '応用問題を7問追加。\n例：高温で乾燥した砂漠での対策。',
     '資料の知識を別の状況で\n使って判断できるかを問える。'),
    ('口頭試問との対応', '筆記と口頭で問う知識が\n同じかを設問ごとに点検しにくい。',
     '筆記23問と口頭6問を\n6テーマの対応表で明示。',
     '筆記で選べたことと、口頭で\n説明できたことのずれを追える。'),
    ('別の設問からの\n正答の手がかり', '別の設問に正答が示される\nケースを少なくとも2問で確認。',
     '旧版で確認した2組は解消。\n関連設問間の手がかりは残る。',
     '他の設問を読んだだけで\n答えが分かる事例を減らした。'),
    ('解答と確信度', '自信がないときは空欄。\n設問ごとの確信度の記録はなし。',
     '全問に回答し、各問に\n確信度1〜3を記録する方式。',
     '推測による正解かどうかを\n自己申告から点検できる。'),
]


def main():
    out = HERE / 'progress_figures' / '表_旧版と新版のペーパーテスト比較.png'
    if out.exists():
        raise FileExistsError(out)
    f = plt.figure(figsize=(13.33, 7.5), facecolor=WHITE)
    line(f,.05,.942,'新版テストの予備検証   |   背景資料',12,TEAL,'bold')
    line(f,.05,.868,'旧版と新版のペーパーテスト比較',26,INK,'bold')
    line(f,.05,.804,'設問の構成、口頭試問との対応、解答方法を比較。',13,MUTED)
    bounds = [.05,.208,.449,.696,.953]
    for j, name in enumerate(['比較項目','旧版','新版','改善した点']):
        start,end=bounds[j:j+2]; color=TEAL if j==3 else BLUE
        rect(f,start,.676,end-start-.004,.073,color,color,.006)
        line(f,(start+end-.004)/2,.713,name,14,WHITE,'bold',ha='center')
    for i, row in enumerate(ROWS):
        y=.617-.095*i
        for j, content in enumerate(row):
            start,end=bounds[j:j+2]; fill=TEAL_BG if j==3 else LIGHT
            rect(f,start,y-.038,end-start-.004,.076,fill,LINE if j<3 else WHITE,.006)
            line(f,start+.011,y,content,11.6 if j==0 else 10.85,TEAL if j==3 else INK,
                 'bold' if j in (0,3) else 'regular')
    line(f,.05,.139,'どちらも選択式。口頭で説明できるかは別に確認が必要。2名の予備検証では筆記と口頭の一致は5/12件。',11.15,INK,'bold')
    line(f,.05,.083,'新版の「低・中・高」の正解基準と識別力は未検証。解答ルールも異なるため点数の単純比較はできない。',10.3,MUTED)
    f.savefig(out,dpi=200,facecolor=WHITE)
    plt.close(f)
    print(out)


if __name__ == '__main__':
    main()
