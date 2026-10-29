"""Plot observed new8 LOPO predictions (low/mid only), not training accuracy."""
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
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':14,'pdf.fonttype':42})
p=pd.read_csv(HERE/'participant_predictions.csv')
p=p[p.evaluation.eq('new8_LOPO')]
metrics=pd.read_csv(HERE/'metrics.csv')
fig,axs=plt.subplots(1,3,figsize=(12,4.8))
for ax,(mode,title) in zip(axs,[('text','テキストのみ'),('audio','音声のみ'),('fusion','テキスト＋音声')]):
    z=p[p['mode'].eq(mode)]
    assert len(z)==8 and z.participant_id.nunique()==8
    cm=confusion_matrix(z.truth,z.predicted,labels=['低','中','高'])
    old=metrics[(metrics.evaluation=='new8_LOPO')&(metrics['mode']==mode)].iloc[0]
    assert np.array_equal(cm,np.asarray(json.loads(old.cm)))
    assert cm[2,:].sum()==0 and cm[:,2].sum()==0
    cm=cm[:2,:2]
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=5)
    for (i,j),n in np.ndenumerate(cm):
        ax.text(j,i,str(n),ha='center',va='center',fontsize=28,color='white' if n>=3 else '#222')
    ax.set_xticks([0,1],['低','中']);ax.set_yticks([0,1],['低','中'])
    ax.set_xlabel('推定ラベル');ax.set_ylabel('正解ラベル')
    ax.set_title(f'{title}\n正解率 {np.trace(cm)/8:.1%}（{np.trace(cm)}/8名）',fontsize=15)
fig.suptitle('新8名内のLOPO：7名で学習し、残り1名を評価',fontsize=17)
fig.text(.5,.025,'82.1%を記録した設定を固定。正解ラベルは低5名・中3名（高なし）。\n高を含む3分類の性能ではなく、低・中の2分類による探索的評価。',ha='center',fontsize=11)
fig.tight_layout(rect=[0,.13,1,.91])
for ext in ['png','pdf']:
    fig.savefig(HERE/f'新8名内LOPO_混同行列_3手法比較.{ext}',dpi=250,bbox_inches='tight',facecolor='white')
plt.close(fig)
print('Saved PNG/PDF; predictions and cached metrics verified.')
