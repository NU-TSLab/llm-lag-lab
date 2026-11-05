"""Plot existing predictions only; no retraining and no source result edits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties

O=Path(__file__).resolve().parent;P=O/'confusion_matrices';LABELS=['低','中','高']
MODELS=['text','audio1','fusion1','audio3_relative','fusion3_relative']
TITLES=['テキスト2特徴','音声1特徴\n補正なし','テキスト＋音声1特徴\n補正なし','音声3特徴\n基準・質問補正あり','テキスト＋音声3特徴\n基準・質問補正あり']

def draw(ax,row,vmax,title):
    cm=np.asarray(json.loads(row.cm),int)
    assert cm.sum()==row.n and np.trace(cm)==row.correct
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax)
    for (i,j),n in np.ndenumerate(cm):ax.text(j,i,str(n),ha='center',va='center',fontsize=17,color='white' if n>vmax*.52 else '#222')
    ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS)
    ax.set_xlabel('推定ラベル');ax.set_ylabel('正解ラベル')
    ax.set_title(title+f'\n{row.accuracy:.1%}（{int(row.correct)}/{int(row.n)}）',fontsize=11,pad=10)

def plot(m,scope,schemes,filename,heading,note):
    z=m[(m.scope==scope)&m.scheme.isin(schemes)]
    vmax=max(np.array(json.loads(c)).max() for c in z.cm)
    fig,axs=plt.subplots(len(schemes),5,figsize=(16.5,4.4*len(schemes)),squeeze=False)
    for k,scheme in enumerate(schemes):
        for j,(model,title) in enumerate(zip(MODELS,TITLES)):
            rr=z[(z.scheme==scheme)&(z.model==model)].iloc[0]
            prefix=('従来LOPO\n' if scheme=='participant_LOPO' else '今回の異被験者分割\n') if len(schemes)>1 else ''
            draw(axs[k,j],rr,vmax,prefix+title)
    fig.suptitle(heading,fontsize=17,y=.98)
    fig.text(.5,.015,note,ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.08 if len(schemes)==1 else .055,1,.91 if len(schemes)==1 else .95],w_pad=2)
    for ext in ['png','pdf']:fig.savefig(P/(filename+'.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    P.mkdir(exist_ok=True)
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font);plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':12,'pdf.fonttype':42})
    answer=pd.read_csv(O/'answer_metrics.csv');participant=pd.read_csv(O/'participant_metrics.csv');long=[]
    # Verify that matrices reproduce the saved prediction rows, rather than relying on labels.
    for unit,metrics,pred in [('answer',answer,pd.read_csv(O/'answer_predictions.csv')),('participant',participant,pd.read_csv(O/'participant_predictions.csv'))]:
        for row in metrics.itertuples():
            z=pred[(pred.scope==row.scope)&(pred.scheme==row.scheme)&(pred.model==row.model)]
            if unit=='participant':z=z[z.aggregation==row.aggregation]
            cm=pd.crosstab(z.truth,z.predicted).reindex(index=LABELS,columns=LABELS,fill_value=0).to_numpy()
            assert np.array_equal(cm,np.array(json.loads(row.cm)))
            for i,y in enumerate(LABELS):
                for j,yp in enumerate(LABELS):long.append(dict(unit=unit,scope=row.scope,scheme=row.scheme,model=row.model,aggregation=getattr(row,'aggregation','none'),truth=y,predicted=yp,count=int(cm[i,j])))
    pd.DataFrame(long).to_csv(P/'混同行列_数値一覧.csv',index=False,encoding='utf-8-sig')
    links=[]
    for scope,name,n in [('old20','旧20名',120),('all28','全28名',168)]:
        filename=f'回答単位_{name}_設問別異被験者分割'
        plot(answer,scope,['mixed_pooled'],filename,f'{name}・{n}回答：設問ごとに異なる被験者を評価用に残す',
             '行＝正解、列＝推定。正解は被験者ラベルを各回答に付与。各回答は1回だけ評価。同じ人の別回答は学習側に含まれる。')
        links.append((filename,'今回の主結果・回答単位'))
        filename=f'回答単位_{name}_従来LOPOとの比較'
        plot(answer,scope,['participant_LOPO','mixed_pooled'],filename,f'{name}・{n}回答：従来LOPOと今回分割の比較',
             '上段＝同じ人の6回答を一括除外。下段＝各設問で異なる人を除外。いずれも回答単位の一致率。色の尺度は同一。')
        links.append((filename,'従来との比較・回答単位'))
        filename=f'回答単位_{name}_設問別独立モデル'
        plot(answer,scope,['mixed_question_models'],filename,f'{name}・{n}回答：同じ設問の他の人だけで学習する参考比較',
             '各設問を別モデルで学習。正解は被験者ラベル。学習数は各モデル19／27回答で、全設問学習より少ない。')
        links.append((filename,'設問別モデル・補足'))
        filename=f'被験者単位_{name}_今回分割の参考集約'
        plot(participant[participant.aggregation=='weighted'],scope,['mixed_pooled'],filename,f'{name}：今回分割の予測を元の被験者へ戻した参考集約',
             '各人の6回答の予測確率を加重平均。各回答は異なるモデルの出力。本人の別回答が学習に含まれ、未知被験者精度ではない。')
        links.append((filename,'被験者単位・参考のみ'))
    lines=['# 混同行列画像','', '学習は再実行せず、保存済みの予測CSVと混同行列の全セルを照合して作成。行＝正解、列＝推定。数値は件数。','',
      '音声1特徴は平均連続発話時間。音声3特徴は発声待ち時間・平均連続発話時間・内部発話割合。正解は被験者の得点由来ラベルであり、回答内容の正誤ラベルではない。','',
      '各図内で色の尺度を統一。PNGは300dpi、PDFは文字・セルを拡大できる形式。既存結果・元音声は変更なし。','']
    for filename,desc in links:lines.append(f'- {desc}：[PNG]({filename}.png) / [PDF]({filename}.pdf)')
    lines+=['','再実行：`./rakuten-env/bin/python 20261105/question_mixed_holdout/plot_confusion_matrices.py`','']
    (P/'画像一覧.md').write_text('\n'.join(lines))
    print('Verified all saved confusion cells against prediction CSVs; generated',len(links),'PNG/PDF figure pairs.')
if __name__=='__main__':main()
