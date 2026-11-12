"""Render historical confusion matrices from saved predictions, without model changes."""
import os,json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none'})
LABELS=['低','中','高'];SCOPES=['all28_LOPO','old20_to_new8'];sources={};summaries=[];saved=[]


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    path=ROOT/path;sources[str(path)]=digest(path)
    return pd.read_csv(path)


def csv_exclusive(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)


def counts(frame,scope):
    assert frame.participant_id.nunique()==len(frame)==(28 if scope=='all28_LOPO' else 8)
    return np.bincount([3*LABELS.index(a)+LABELS.index(b) for a,b in zip(frame.truth,frame.predicted)],minlength=9).reshape(3,3)


def figure(name,title,conditions,load,note):
    cols=len(conditions);fig,axes=plt.subplots(2,cols,figsize=(4.25*cols,9.0),squeeze=False)
    for row,scope in enumerate(SCOPES):
        for col,(condition,label) in enumerate(conditions):
            f=load(scope,condition).sort_values('participant_id');cm=counts(f,scope);n=len(f);correct=int(cm.trace())
            ax=axes[row,col];ax.imshow(cm,cmap='Blues',vmin=0,vmax=12 if row==0 else 5)
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=21,color='white' if cm[i,j]>(6 if row==0 else 2.5) else 'black')
            ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('予測した理解度')
            ax.set_ylabel(('28名LOPO' if row==0 else '旧20名→追加8名')+'\n正解の理解度' if col==0 else '正解')
            ax.set_title(label+f'\n{correct}/{n}名（{100*correct/n:.1f}%）',fontsize=12,pad=12)
            summaries.append(dict(figure=name,scope=scope,condition=condition,n=n,correct=correct,accuracy=correct/n,cm=json.dumps(cm.tolist())))
            for r in f.itertuples():saved.append(dict(figure=name,scope=scope,condition=condition,participant_id=r.participant_id,truth=r.truth,predicted=r.predicted))
    fig.suptitle(title,fontsize=17,y=.985)
    fig.text(.5,.014,'行＝ペーパーテスト得点由来の正解、列＝予測。数値は人数。追加8名には高の正解例なし。\n'+note,ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.085,1,.94),h_pad=5,w_pad=2)
    for ext in ['png','pdf','svg']:
        path=OUT/f'{name}.{ext}';assert not path.exists();fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    old='20261029/six_step_diagnostics/'
    base=read(old+'02_predictions.csv')
    def baseload(scope,condition):return base[(base.evaluation==scope)&(base.condition==condition)&(base['mode']=='fusion')]
    grids={}
    for spec in ['factor_00000','factor_00001','factor_11111']:
        path=ROOT/(old+'grid_results/'+spec+'.json');sources[str(path)]=digest(path);grids[spec]=json.loads(path.read_text())
    def gridload(scope,condition):
        r=grids[condition]['predictions'][scope]['fusion']
        f=pd.DataFrame(dict(participant_id=r['ids'],truth=r['truth'],predicted=r['predicted']))
        summary=[z for z in grids[condition]['summary'] if z['evaluation']==scope and z['mode']=='fusion'][0]
        assert counts(f,scope).tolist()==summary['cm']
        return f
    figure('図1_1029_発話検出設定','10月29日：発話検出設定の変更（テキスト＋音声）',
        [('factor_00000','従来設定'),('factor_00001','短い活動の除外基準だけ変更\n0.10秒→0.08秒'),('factor_11111','5項目を全て候補設定へ変更')],gridload,
        '分類器・ラベル・特徴数は共通。5項目の変更は探索的比較であり、独立最終評価ではない。')
    figure('図2_1029_基準音声の区間','10月29日：基準音声の使用区間（テキスト＋音声）',
        [('winner','基準音声全体'),('first_half','基準音声の前半のみ'),('second_half','基準音声の後半のみ')],baseload,
        '音声特徴は基準に対する相対差。切り出し内容と発声待ち時間の起点の影響を含む。')
    figure('図3_1029_補正式','10月29日：個人差補正の計算方法（テキスト＋音声）',
        [('winner','安定化相対差'),('simple_difference','単純差：回答−基準'),('no_baseline','基準音声による補正なし')],baseload,
        '同じ3音声特徴を使用。基準音声補正なしでも学習側の尺度変換等は実施。')
    figure('図4_1029_測定設定の統一','10月29日：回答と基準の測定設定（テキスト＋音声）',
        [('winner','回答・基準とも新設定'),('answer_win_baseline_default','回答だけ新設定\n基準は従来設定'),('answer_default_baseline_win','基準だけ新設定\n回答は従来設定')],baseload,
        '回答と基準音声の特徴値を測る設定だけを比較。モデルは各条件で学習し直している。')
    swap=read(old+'02_feature_swap_predictions.csv')
    def swapload(scope,condition):return swap[(swap.evaluation==scope)&(swap.condition==condition)&(swap['mode']=='fusion')]
    figure('図5_1029_特徴別の測定更新','10月29日：どの特徴の測定更新が影響したか',
        [('features_000','3特徴とも従来測定'),('features_010','連続発話時間だけ新測定'),('features_110','連続発話時間と\n発声待ち時間を新測定')],swapload,
        '入力特徴は常に3種類。各特徴について回答・基準の両方の測定値を置き換えた。')
    gate=read('20261105/selective_audio_gate/participant_predictions.csv')
    def gateload(scope,condition):return gate[(gate.scope==scope)&(gate.method==condition)]
    figure('図6_1105_音声切替','11月5日：必要そうな人だけ音声を使う方法の比較',
        [('text','テキストのみ'),('late_equal_raw','常時50：50の確率融合\n温度校正なし'),('selective_participant','条件に応じて音声を使用\n学習側で切替基準を選択'),('early_fusion_reference','従来の特徴量統合\nテキスト・音声を同時入力')],gateload,
        '切替条件・比率・温度は学習側のLOPOで選択。追加8名では不一致時に音声75%を固定適用。')
    csv_exclusive('混同行列_数値一覧.csv',summaries);csv_exclusive('図の元データ_匿名予測.csv',saved)
    for path,value in sources.items():assert digest(Path(path))==value
    csv_exclusive('参照元ハッシュ.csv',[dict(path=k,sha256=v) for k,v in sources.items()])
    with (OUT/'図表の説明.md').open('x',encoding='utf-8') as f:
        f.write('''# 10月29日・11月5日の混同行列

いずれも保存済みの被験者別予測から再集計した。再学習・閾値再探索・ラベル変更は行っていない。行が正解、列が予測。クラス順は低・中・高で、追加8名の高の行は正解例がないため全て0となる。

上段は28名LOPO、下段は旧20名学習→追加8名。同じ図内でも上段と下段では学習集団が異なる。全28名は過去に探索済みであり、独立した最終性能を示す図ではない。

- 図1：従来19名→短い活動の除外基準だけ変更16名→全5項目変更23名。単独変更と全変更を混同しない。
- 図2：基準全体23名、前半19名、後半14名。追加群では全体4名、前半2名、後半5名となり、効果は群に依存する。
- 図3：相対差23名、単純差21名、補正なし15名。ここでの補正なしは音声の個人差補正を外したという意味。
- 図4：両方新設定23名、片方だけ新設定はいずれも18名。測定の統一が関係した可能性がある。
- 図5：従来19名、平均連続発話時間を更新21名、発声待ち時間も更新23名。特徴を削除・追加した比較ではない。
- 図6：28名ではテキスト14名、常時確率融合22名、切替21名、従来特徴量統合23名。追加群では6名、4名、3名、4名。切替による追加群の低下はテキスト正解3名を悪化させ、救済0名だった。

画像は横並び比較のPNG300dpi、同名PDF・SVG。発表資料へ拡大して貼る場合はPDFまたはSVGが鮮明。条件名を短縮した図のため、本文では前処理・切替仕様の説明を併記する。build.pyで再生成できるが、上書き防止のため再実行先は新規フォルダを用いる。元の予測・過去結果は変更していない。
''')
    print(pd.DataFrame(summaries)[['figure','scope','condition','correct']].to_string(index=False))


if __name__=='__main__':main()
