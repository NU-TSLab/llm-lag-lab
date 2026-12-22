from shared import *
from scipy.stats import spearmanr
import sys
sys.path.insert(0,str(H))
from extract import one
from types import SimpleNamespace
from time import perf_counter
x=get("detected")
assert len(x)==420
a=m.get('vad')
x=x.merge(a[['id','condition','q','active_seconds','ratio']],on=['id','condition','q'],validate='one_to_one')
assert (x[['N_count','V_count','E_count']]>0).all().all()
out=[]
for k in 'NVE':
    x['rate_active']=x[k+'_count']/x.active_seconds
    np.testing.assert_allclose(x[k],x.rate_active*x.ratio)
    for n in [10,14]:
        s=x[(x.condition!='main')&(x.selected|(n==14))]
        b=s.groupby(['id','condition'])['rate_active'].mean().unstack()
        delta=b.easy-b.difficult
        out.append(dict(n=n,key=k,easy=b.easy.mean(),technical=b.difficult.mean(),
           rho=spearmanr(np.r_[delta,-delta],np.repeat([1,0],n)).statistic))
print(out)
if not (H/'tables/active_time_posthoc.csv').exists():save("active_time_posthoc",out)
b=m.get("main_means_relative").set_index("id").join(get("main_means_relative").set_index("id")[list("NVE")])
if not (H/'tables/relation.csv').exists():save('relation',b[list("RTLNVES")].corr(method="spearman").rename_axis("key").reset_index())
mt=get("metrics").set_index(['mode','key'],verify_integrity=True)
assert len(mt)==711
pr=get("predictions")
assert not pr.duplicated(['mode','key','id']).any()
for key,g in pr.groupby(['mode','key']):
    assert len(g)==32 and (g.truth==g.pred).sum()==mt.loc[key,'correct']
print('validated',len(pr))
paths={h:path for i,t,q,sel,path,h in m.paths()}
# Additional timing for the same recording as the Whisper test (nearest mean).
g=a[(a.condition=='main')&(a.q!='normal')]
row=g.loc[(g.duration-g.duration.mean()).abs().idxmin()]
times=[]
for _ in range(5):
    t=perf_counter()
    v=one((paths[row.sha],SimpleNamespace(**row.to_dict())))
    v['elapsed']=perf_counter()-t
    times.append(v)
    prev=x[(x.id==row.id)&(x.q==row.q)].iloc[0]
    for k in 'NVEnve':assert abs(prev[k]-v[k])<1e-9
print(pd.DataFrame(times)[['duration','io','shared','tN','tV','tE','elapsed']].median())
save('timing',times)
