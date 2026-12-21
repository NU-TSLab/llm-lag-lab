from base import *
# Only for the first, auxiliary timing run: replace the temporary column label.
p=D/'timing32_metrics.csv'
z=get('timing32_metrics')
if 'n_features' not in z:
    assert (z.n<=5).all()
    z['n_features']=z.n
    z['n']=32
    z.to_csv(p,index=False,encoding='utf-8-sig')
assert (z.n==32).all()
print(z.sort_values(['correct','macro_f1'],ascending=False).groupby('mode').head(4)[['mode','key','correct','macro_f1','cv_mean']])
