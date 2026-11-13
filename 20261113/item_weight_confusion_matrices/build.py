"""Saved-result-only confusion plots for difficulty-weighted labels, no refitting."""
from pathlib import Path
import os,json,hashlib
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
SRC=ROOT/'20261112/item_difficulty_weighting'
os.environ['MPLCONFIGDIR']=str(OUT/'runtime_cache/matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
plt.rcParams.update({'font.family':'IPAexGothic','font.size':12,'pdf.fonttype':42,'svg.fonttype':'none'})
LABELS=['低','中','高']
NAMES={'text':'テキストのみ（共通）','audio3':'音声3特徴のみ','fusion3':'テキスト＋音声3特徴',
       'audio1':'内部発話割合のみ','fusion1':'テキスト＋内部発話割合'}


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(fig,name):
    for ext in ['png','pdf','svg']:
        p=OUT/f'{name}.{ext}';assert not p.exists();fig.savefig(p,dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def draw(ax,cm,normalized,vmax):
    support=cm.sum(1,keepdims=True)
    pct=np.divide(100*cm,support,out=np.zeros_like(cm,dtype=float),where=support>0)
    values=pct if normalized else cm;ax.imshow(values,cmap='Blues',vmin=0,vmax=vmax)
    for i in range(3):
        for j in range(3):
            label=f'{pct[i,j]:.1f}%\n({cm[i,j]:,})' if normalized else str(cm[i,j])
            ax.text(j,i,label,ha='center',va='center',fontsize=13 if normalized else 23,
                    color='white' if values[i,j]>vmax*.55 else 'black')
    ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS)
    ax.set_xlabel('予測した理解度',labelpad=8);ax.set_ylabel('正解の理解度',labelpad=8)


def main():
    source=SRC/'metrics_final.csv';before=digest(source);m=pd.read_csv(source);records=[]
    plans=[('weighted_all28','全28名から配点を作成','主比較'),('weighted_train_only','学習者だけから配点を作成','追加検証')]
    for scheme,schemejp,prefix in plans:
        for scope,scopejp,short in [('LOPO28','28名LOPO','28名LOPO'),('holdout22_6','22名学習・6名評価（20,000分割）','22名学習6名評価')]:
            selected=m[(m.scheme==scheme)&(m.scope==scope)].set_index('model');normalized=scope=='holdout22_6'
            cms={model:np.array(json.loads(r.cm)) for model,r in selected.iterrows()}
            vmax=100 if normalized else max(cm.max() for cm in cms.values())
            fig,axes=plt.subplots(2,3,figsize=(12.4,11.5))
            fig.subplots_adjust(left=.09,right=.98,bottom=.13,top=.85,wspace=.38,hspace=.85)
            for row,models in enumerate([['text','audio3','fusion3'],['text','audio1','fusion1']]):
                for col,model in enumerate(models):
                    r=selected.loc[model];cm=cms[model];ax=axes[row,col]
                    assert cm.sum()==r.repeated_test_events and cm.trace()==r.correct
                    assert np.isclose(cm.trace()/cm.sum(),r.accuracy)
                    draw(ax,cm,normalized,vmax)
                    score=f'平均正解率 {100*r.accuracy:.1f}%' if normalized else f'{int(r.correct)}/28名・正解率 {100*r.accuracy:.1f}%'
                    ax.set_title(NAMES[model]+'\n'+score,fontsize=12,pad=14)
                    records.append(dict(scheme=scheme,scope=scope,model=model,cm=json.dumps(cm.tolist()),correct=int(r.correct),n_events=int(r.repeated_test_events),accuracy=r.accuracy))
            fig.suptitle(f'{prefix}：難易度重み付け再採点後の混同行列\n{scopejp}／{schemejp}',fontsize=16,y=.975)
            note='各セルは人数。' if not normalized else '各セルは行内割合、括弧内は延べ評価回数。同じ28名の反復評価であり、独立した人数ではない。'
            scoringnote='新しい固定ラベル：低19名・中7名・高2名。' if scheme=='weighted_all28' else '配点と正解ラベルは分割ごとの学習者から推定。固定ラベルによる主比較とは区別する。'
            fig.text(.5,.055,'行＝正解、列＝予測。'+note+'\n上段：音声3特徴の比較。下段：内部発話割合1特徴の比較。テキストのみは共通。\n'+scoringnote,
                ha='center',va='center',fontsize=9)
            name=f'{prefix}_{short}_全モデル比較';save(fig,name)
            # Single-panel assets are convenient for placing independently on slides.
            for model in ['text','audio3','fusion3','audio1','fusion1']:
                r=selected.loc[model];fig,ax=plt.subplots(figsize=(5.2,5.3));draw(ax,cms[model],normalized,vmax)
                ax.set_title(NAMES[model]+f'\n正解率 {100*r.accuracy:.1f}%',fontsize=13,pad=12)
                fig.suptitle(f'{prefix}・{short}',fontsize=12,y=.985)
                fig.text(.5,.015,('行内割合・括弧内は延べ評価回数。' if normalized else '行＝正解、列＝予測。数値は人数。')+'\n'+('学習側だけで配点推定。' if scheme=='weighted_train_only' else '全28名で配点推定。'),ha='center',fontsize=8)
                fig.tight_layout(rect=(0,.09,1,.91));save(fig,f'{prefix}_{short}_{model}')
    assert digest(source)==before
    with (OUT/'混同行列_数値.csv').open('x',encoding='utf-8-sig',newline='') as f:
        pd.DataFrame(records).drop_duplicates(['scheme','scope','model']).to_csv(f,index=False)
    text='''# 再採点後の混同行列

2026年11月13日作成。2026年11月12日の保存済みmetrics_final.csvを再集計し、図を生成した。モデル再学習・配点変更・正解ラベル変更は行っていない。

## 主比較：全28名の正答率から配点を作成

- [28名LOPO・全モデル](主比較_28名LOPO_全モデル比較.png)
- [22名学習・6名評価・全モデル](主比較_22名学習6名評価_全モデル比較.png)

## 追加検証：学習者だけの正答率から配点を作成

- [28名LOPO・全モデル](追加検証_28名LOPO_全モデル比較.png)
- [22名学習・6名評価・全モデル](追加検証_22名学習6名評価_全モデル比較.png)

各画像の上段はテキスト・音声3特徴・統合、下段はテキスト・内部発話割合のみ・統合。テキストは同じ結果を比較のため再掲した。

行が正解、列が予測。28名LOPOは人数、22/6は20,000分割を合計した行内割合と括弧内の延べ評価回数。延べ回数を独立した被験者数として扱わない。全28名は既に探索済みで、未使用の最終性能の確認ではない。追加検証は分割により配点・正解ラベル自体が変わる点にも注意。

単独画像も保存した。ファイル末尾のtextはテキスト、audio3は音声3特徴、fusion3はその統合、audio1は内部発話割合、fusion1はその統合。PNG300dpi・PDF・SVGを出力。拡大してスライドへ貼る場合はPDF・SVGを推奨。
'''
    with (OUT/'図表一覧.md').open('x',encoding='utf-8') as f:f.write(text)
    with (OUT/'検証.json').open('x',encoding='utf-8') as f:json.dump(dict(source=str(source),source_sha256=before,source_unchanged=True,
        all_matrices_sum_and_accuracy_checked=True,models_per_scope=5,scoring_schemes=2,evaluation_types=2,
        figures=24,formats=['png','pdf','svg'],no_model_rerun=True),f,ensure_ascii=False,indent=2)
    print('Created4 comparison boards +20 individual matrices in PNG/PDF/SVG. Source unchanged.')


if __name__=='__main__':main()
