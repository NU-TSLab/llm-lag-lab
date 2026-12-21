from models import *
sys.path.insert(0,str(H))
from pilot import corrdiff
z=get('seven')
s=z[z.selected&(z.condition!='main')].groupby(['id','condition'])[['mora','speech_span_seconds','active_seconds']].sum()
out=[]
for v in ['speech_span_seconds','active_seconds']:
    t=(s.mora/s[v]).unstack()
    out.append(dict(duration=v,easy=t.easy.mean(),technical=t.difficult.mean(),rho=corrdiff((t.easy-t.difficult).to_numpy())))
save('pooled_speed',out)
rows=[]
for slug in ['main','two','four','articulation','filtered','raw']:
    with np.load(H/'cache'/(slug+'.npz')) as f:
        for mode in modes:
            for j,k in enumerate(f['keys']):
                met=stats(apply(f['p'][j],mode),Y,mode)[0]
                rows.append(dict(condition=slug,mode=mode,key=k,correct=met['correct'],macro_f1=met['macro_f1']))
save('sensitivity',rows)
print(pd.DataFrame(rows).query("key in ['RF','RFS','RPFS','TLRFSW','TLRPFSW','W','S']").pivot(index=['mode','key'],columns='condition',values='correct').to_string())
# Nested selection stability per feature
a=get('main_chosen')
counts=[]
for (mode,scope),g in a.groupby(['mode','scope']):
    for k in K:counts.append(dict(mode=mode,scope=scope,feature=k,selected=int(g.chosen.str.contains(k).sum())))
save('frequency',counts)
m=get('main_metrics')
g=m[m.key.isin(['RF','RPF','RFS','RPFS','TL','P','F','R','S','TLR','L','text'])].copy()
print(g[['mode','key','correct','correct_nonmatch','macro_f1','low_correct','mid_correct','high_correct']].to_string(index=False))
# Selected subsets in ranking order; avoid double counting P.
top=get('pilot').query('n==10')
order=top.iloc[np.argsort(-top.rho.abs().to_numpy())].feature.tolist()
res=[]
for n in range(1,8):
    for remove in [False,True]:
        key=''.join(k for k in K if k in order[:n])
        if remove and set('RPF')<=set(key):key=key.replace('P','')
        j=m[m.key==key].set_index('mode')
        res.append(dict(top_n=n,drop_overlap=remove,key=key,text=14,audio=j.loc['audio','correct'],fusion=j.loc['fusion80','correct']))
save('by_rank',res)
print(pd.DataFrame(res).to_string(index=False))
print(get('main_confusion').query("key in ['RF','text']").pivot(index=['mode','truth'],columns='pred',values='count'))
