from shared import *
import importlib.util
def previous(name):
    spec=importlib.util.spec_from_file_location('previous_'+name,H.parent/'20261221_seven'/(name+'.py'))
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
pilot,correlation=map(previous,['pilot','correlation'])
from scipy.stats import spearmanr
d=get('features')
pilot.save=correlation.save=save
if not (H/'tables/pilot_omit.csv').exists():pilot.pilot(d,'NVE','pilot')
pilot.pilot(d.rename(columns={'n':'u'}),'uve','variation')
correlation.correlations(d,'NVE','main')
correlation.correlations(d.rename(columns={'n':'u'}),'uve','var')
out=[]
for subset,df in [('10',d[(d.condition!='main')&d.selected]),('32',d[(d.condition=='main')&(d.q!='normal')])]:
    for var in 'NVEnve':
        ref='S' if var.isupper() else 'W'
        unit=df.groupby(['id','condition'])[[ref,var]].mean()
        row=dict(sample=subset,method=var,ref=ref,n=len(df),answer=spearmanr(df[var],df[ref]).statistic,
            unit=spearmanr(unit[var],unit[ref]).statistic,
            raw_mean=df[var].mean(),reference_mean=df[ref].mean())
        if subset=='10':
            diff=unit.xs('easy',level=1)-unit.xs('difficult',level=1)
            row['delta_rho']=spearmanr(diff[var],diff[ref]).statistic
        else:
            old=m.get('main_means_relative').set_index('id')
            new=get(('main' if ref=='S' else 'var')+'_means_relative').set_index('id').loc[old.index]
            row['corrected_rho']=spearmanr(old[ref],new['u' if var=='n' else var]).statistic
        out.append(row)
save('whisper_comparison',out)
print(pd.DataFrame(out).round(3))
