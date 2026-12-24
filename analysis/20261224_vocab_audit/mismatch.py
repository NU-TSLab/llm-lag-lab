"""Read-only audit of ambiguous general word lookup, not a change to classification."""
from usage import *
import sys,psycopg2,itertools
sys.path.insert(0,str(R))
import specialized_utils as su
def calc(z):
    if not any(t['kind']=='exact' for t in z) and sum(t['value']>0 for t in z)<=1:return 0.
    w=[(t['value']+1)**.35 for t in z]
    return round(sum(a*b['value'] for a,b in zip(w,z))/sum(w),2)
c=records()
names=sorted(set(t['matched_term'] for z in c for t in z['rag_trace'] if t['kind']=='semantic'))
with psycopg2.connect(su.PGVECTOR_CONNECTION_STRING,options='-c default_transaction_read_only=on -c statement_timeout=60000',connect_timeout=5) as db,db.cursor() as cur:
    cur.execute('show transaction_read_only')
    assert cur.fetchone()[0]=='on'
    cur.execute('select lemma,min(difficulty),max(difficulty),count(*) from vocab_difficulty where lemma=any(%s) group by lemma having min(difficulty)<=2 and max(difficulty)>2',[names])
    amb={s:(l,h,n) for s,l,h,n in cur.fetchall()}
out=[]
for z in c:
    tr=z['rag_trace'];assert calc(tr)==z['rag']
    both=[]
    for i,t in enumerate(tr):
        if t['kind']=='semantic' and t['matched_term'] in amb and t['similarity']>=.5:
            b=int(rag[t['matched_term']]['level'])
            both.append((i,round(1+(b-1)*t['similarity'],2)))
    if not both and z['rag']==z['save_rag']:continue
    vals=set()
    for mask in itertools.product((0,1),repeat=len(both)):
        trial=[r.copy() for r in tr]
        for (i,v),h in zip(both,mask):trial[i]['value']=v*h
        vals.add(calc(trial))
    out.append(dict(ID=z['pid'],設問=z['q'],保存値=z['save_rag'],再現値=z['rag'],結果='一致' if z['save_rag']==z['rag'] else '不一致',一般語判定が分かれる類似語=' / '.join(tr[i]['matched_term'] for i,_ in both),一般語判定のみ変えた計算値=' / '.join(map(str,sorted(vals))),保存値を説明可能='はい' if z['save_rag'] in vals else 'いいえ'))
if out:save('直近_一般語判定の重複点検',out)
print(len(out),C.Counter((r['結果'],r['保存値を説明可能']) for r in out))

