"""Reaggregate saved predictions only; no model fitting or audio access."""
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
src = out.parents[1] / '20261222_nine'
metrics = pd.read_csv(src/'tables/metrics.csv')
people = pd.read_csv(src/'tables/predictions.csv')
full = 'TLRPGD'
classes = np.array(list('低中高'))
text = people[people.key=='text'].sort_values('id')
q = text[['p_low','p_mid','p_high']].to_numpy()
y = np.array(['低中高'.index(v) for v in text.truth])
assert np.bincount(y).tolist()==[12,9,11]
with np.load(src/'cache/nine.npz') as z:
    ix = [i for i,k in enumerate(z['keys']) if set(k)<=set(full)]
    keys = z['keys'][ix].tolist()
    inner, outer = z['inner'][:,ix], z['p'][ix]
assert len(set(keys))==len(keys)==63

def label(p, votes, mode):
    if mode=='audio':
        return p.argmax(-1)
    f = .8*p + .2*votes
    return np.where((abs(f-f.max(-1,keepdims=True))<=1e-13).sum(-1)>1,1,f.argmax(-1))

cross, add, selections = [], [], []
for mode in ('audio','fusion80'):
    m = metrics[metrics['mode']==mode].set_index('key').loc[keys]
    pred = label(outer,q,mode)
    assert np.array_equal((pred==y).sum(1),m.correct)
    saved = people[people['mode']==mode].pivot(index='key',columns='id',values='pred').loc[keys,text.id]
    assert np.array_equal(classes[pred],saved)
    good = (text.pred==text.truth).to_numpy()
    for key,p in zip(keys,pred):
        for c in range(3):
            a = good[y==c]
            b = p[y==c]==c
            cross.append([mode,key,classes[c],sum(a&b),sum(~a&b),sum(a&~b),sum(~a&~b)])
    for ch in full:
        d = np.array([m.loc[''.join(j for j in full if j in b+ch),'correct'] - m.loc[b,'correct']
                      for b in keys if ch not in b])
        assert len(d)==31
        add.append([mode,ch,sum(d>0),sum(d==0),sum(d<0),d.mean()])
    for i in range(32):
        train = np.arange(32)!=i
        assert np.isnan(inner[i,:,i]).all() and np.isfinite(inner[i][:,train]).all()
        u = label(inner[i][:,train],q[train],mode)
        v = y[train]
        count = (u==v).sum(1)
        hot, real = np.eye(3)[u],np.eye(3)[v]
        f1 = (2*(hot*real).sum(1)/(hot+real).sum(1)).mean(1)
        j = max(range(len(keys)),key=lambda j:(count[j],round(f1[j],13),-len(keys[j]),-j))
        selections.append([mode,text.id.iloc[i],keys[j],classes[y[i]],classes[pred[j,i]],int(pred[j,i]==y[i])])
    rows=[s for s in selections if s[0]==mode]
    print(mode,sum(s[-1] for s in rows),Counter(s[2] for s in rows),Counter(s[3] for s in rows if s[-1]))

for filename,rows,cols in [
    ('paired',cross,'方式 予測用音声特徴 筆記 両方正解 テキスト誤→正 テキスト正→誤 両方誤'),
    ('add_one',add,'方式 追加特徴 増加 同数 減少 平均増減人数'),
    ('nested63',selections,'方式 評価ID 学習側選択 筆記 予測 正解フラグ')]:
    pd.DataFrame(rows,columns=cols.split()).to_csv(out/(filename+'.csv'),encoding='utf-8-sig',index=False)
