from models import *
sys.path.insert(0,str(H));from pilot import corrdiff
df=get('seven')
selected=df[(df.selected)&(df.condition!='main')]
z=selected.groupby(['id','condition'])[['mora','speech_span_seconds','active_seconds']].sum()
for v in ['speech_span_seconds','active_seconds']:
    t=(z.mora/z[v]).unstack()
    print(v,corrdiff((t.easy-t.difficult).to_numpy()))
r=get('main_metrics')
top=get('pilot').query('n==10').set_index('feature')
hs=''.join(k for k in K if abs(top.loc[k,'rho'])>=.7)
assert hs=='RPF'
print(r[r.key.isin(['RF','RPF','RFS','RPFS','TL','text','TLRP','nested6','nested7'])][['mode','key','correct','macro_f1','low_correct','mid_correct','high_correct','correct_nonmatch','improved','harmed','cv_mean','holm']])
keys=['text','RF','RPF','RP','PF','RFS','RPFS',*list(K),'TL','TLR','TLRP','TLRFSW',K,'nested7','nested6']
save('selected',r[r.key.isin(keys)])
for mode in modes:
    v=r[(r['mode']==mode)&(r.n_features>0)]
    print(mode,'lowest p',v.holm.min())
    save('rank_'+mode,v.sort_values(['correct','macro_f1','n_features'],ascending=[False,False,True]))
