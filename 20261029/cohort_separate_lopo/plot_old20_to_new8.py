"""Three-class confusion matrices: fit old20, predict new8, no new8 LOPO."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from sklearn.metrics import confusion_matrix

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'six_step_diagnostics'
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':14,'pdf.fonttype':42})
p=pd.read_csv(SOURCE/'02_predictions.csv')
p=p[(p.condition=='winner')&(p.evaluation=='old20_to_new8')].copy()
metrics=pd.read_csv(SOURCE/'02_metrics.csv')
fig,axs=plt.subplots(1,3,figsize=(12,5.2))
rows=[]
for ax,(mode,title) in zip(axs,[('text','テキストのみ'),('audio','音声のみ'),('fusion','テキスト＋音声')]):
    z=p[p['mode']==mode]
    assert len(z)==8 and z.participant_id.nunique()==8
    cm=confusion_matrix(z.truth,z.predicted,labels=['低','中','高'])
    ref=metrics[(metrics.condition=='winner')&(metrics.evaluation=='old20_to_new8')&(metrics['mode']==mode)].iloc[0]
    assert np.array_equal(cm,np.array(json.loads(ref.cm)))
    assert cm.sum()==8 and cm[2,:].sum()==0
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=5)
    for (i,j),n in np.ndenumerate(cm):
        ax.text(j,i,str(n),ha='center',va='center',fontsize=25,color='white' if n>=3 else '#222')
        rows.append(dict(model=title,true_label=['低','中','高'][i],predicted_label=['低','中','高'][j],count=int(n)))
    ax.set_xticks(range(3),['低','中','高']);ax.set_yticks(range(3),['低','中','高'])
    ax.set_xlabel('推定ラベル');ax.set_ylabel('正解ラベル')
    ax.set_title(f'{title}\n正解率 {np.trace(cm)/8:.1%}（{np.trace(cm)}/8名）',fontsize=15)
fig.suptitle('旧20名で学習したモデルによる新8名の推定',fontsize=17)
fig.text(.5,.025,'82.1%設定を使用した被験者単位の結果。新8名によるモデルの再学習は行わない。\n新8名の正解は低5名・中3名・高0名。設定自体は28名の結果から選択済みのため探索的評価。',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.15,1,.91])
for ext in ['png','pdf']:
    fig.savefig(HERE/f'旧20名学習_新8名推定_混同行列_3手法比較.{ext}',dpi=250,bbox_inches='tight',facecolor='white')
plt.close(fig)
pd.DataFrame(rows).to_csv(HERE/'旧20名学習_新8名推定_混同行列.csv',index=False,encoding='utf-8-sig')
p.to_csv(HERE/'旧20名学習_新8名推定_被験者別結果.csv',index=False,encoding='utf-8-sig')
print('Saved PNG/PDF/CSV; matrices verified against prior metrics and participant predictions.')
