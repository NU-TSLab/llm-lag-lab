from base import *
d=raw(get('vad'))
a=d[d.condition!='main']
print(a.groupby(['id','selected']).size())
print(d.assign(no=d.runs==1).groupby(['condition','selected']).no.agg(['size','sum']))
print(d[d.runs==1].groupby('condition').duration.describe())
paths0=list(paths())
parts={p.name.rsplit('_q',1)[0].casefold():i for i,o,q,t,p,h in paths0 if o!='main' and t}
matches={i for i,o,q,t,p,h in paths0 if o=='main' and q!='normal' and p.name.rsplit('_q',1)[0].casefold() in parts}
print(len(matches))
save('overlap',dict(id=IDS,filename_match=[i in matches for i in IDS]))
print(d.speech_span_seconds.describe())
print(d.query('condition=="main" and q=="normal"').runs.describe())
