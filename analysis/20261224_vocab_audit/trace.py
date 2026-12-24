from pathlib import Path
import os,sys,json,hashlib,csv,ast,inspect,io,contextlib,functools,psycopg2
os.umask(0o077)
H=Path(__file__).resolve().parent;A=H.parent;ROOT=A.parent
V=ROOT/'20261022/vocabulary_stability_repair'
L=A/'20261221_lopo34'
sys.path[:0]=[str(ROOT),str(V),str(A/'20261223_text_weights')]
from data import texts,x,pd,np
import specialized_utils as su
import audit_db,scorer
def ro(*a,**kw):
    kw.update(options="-c default_transaction_read_only=on -c statement_timeout=60000",connect_timeout=6)
    c=conn(*a,**kw)
    with c.cursor() as cur:
        cur.execute("show transaction_read_only")
        assert cur.fetchone()[0]=='on'
    return c
conn=psycopg2.connect
psycopg2.connect=ro
snap=json.loads((V/'technical_terms_snapshot.json').read_text())
for key,uri in [('Perovskite_db',audit_db.url),('ragdb',su.PGVECTOR_CONNECTION_STRING)]:
    c=ro(uri)
    with c.cursor() as cur:
        cur.execute('select current_database()')
        assert cur.fetchone()[0]==key
        cur.execute('select id,term,frequency,freq_level'+(',embedding' if key!='ragdb' else '')+' from technical_terms order by id')
        t=cur.fetchall()
        if key!='ragdb':
            assert len(snap)==len(t) and all(list(r)==[s[k] for k in ('id','term','frequency','freq_level','embedding')] for r,s in zip(t,snap))
        with (H/(key+'.csv')).open('x',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['id','term','frequency','level']);w.writerows(r[:4] for r in t)
        print(key,len(t),flush=True)
    c.close()
import spacy,torch
from embedding_utils import PlamoEmbedder
torch.set_num_threads(5);torch.set_num_interop_threads(1);torch.manual_seed(42)
nlp=spacy.load('ja_ginza')
load=spacy.load
spacy.load=lambda m,*a,**kw:nlp if m=='ja_ginza' and not a and not kw else load(m,*a,**kw)
emb=PlamoEmbedder();emb.model.eval()
emb.encode=functools.lru_cache(maxsize=1500)(emb.encode)
stable=scorer.StableScorer(nlp,emb.encode)
prev=json.loads((A/'20261214_main_level_2/tables/extraction.json').read_text())
assert hashlib.sha256(Path(su.__file__).read_bytes()).hexdigest()==prev['specialized_sha256']
# Inject observation of each append, without changing calculations.
tree=ast.parse(inspect.getsource(su.get_specialized_difficulty_for_terms))
class Log(ast.NodeTransformer):
    def visit_Expr(self,node):
        if ast.unparse(node).startswith('adopted.append('):
            return [node,ast.parse('record(locals())').body[0]]
        return node
def record(d):
    k='exact' if d['row'] and len(d['row'])==1 else 'semantic' if d['row'] else 'none'
    log.append(dict(candidate=d['t_clean'],matched_term=d['t_clean'] if k=='exact' else d.get('near_term','') if k=='semantic' else '',kind=k,
     value=d['adopted'][-1],similarity=d.get('sim') if k=='semantic' else None,general=d.get('is_general',False) if k=='semantic' else False))
env={**vars(su),'record':record}
exec(compile(ast.fix_missing_locations(Log().visit(tree)),'<trace>','exec'),env)
predict=env['get_specialized_difficulty_for_terms']
idx=['participant_id','question_id']
ids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
arch={(ids[r['participant_id']],r['question_id']):r for r in json.loads((V/'scoring_traces_168.json').read_text())}
lr=pd.read_csv(A/'20261210_lopo32/results/features_192_answers.csv')
assert x[idx].equals(lr[idx])
df=x.copy()
df['vocabulary_score']=lr.vocabulary_score
df['body']=texts
new=pd.read_csv(L/'tables/new_text_features.csv').merge(pd.read_csv(L/'private/文字起こし.csv'),on=idx,validate='one_to_one').rename(columns={'transcript':'body'})
df=pd.concat([df,new],ignore_index=True)
assert len(df)==204 and not df.duplicated(idx).any()
with (H/'replay.jsonl').open('x') as out:
    for i,r in df.iterrows():
        p,q=r.participant_id,r.question_id
        if (p,q) in arch:
            a=arch[p,q]
            assert a['text']==r.body
            val,trace=a['v1'],a['v1_trace']
        else:val,trace=stable.v1(r.body)
        log=[];buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            terms=su.extract_named_entities(r.body)
            result=predict(terms,emb)
        assert 'SQLエラー' not in buf.getvalue() and '_is_general_wordスキップ' not in buf.getvalue()
        row=dict(pid=p,q=q,body=r.body,v1=val,save_v1=r.vocabulary_score,v1_trace=trace,rag=result,save_rag=r.vocab,
           rag_trace=log,terms=len(terms),expected_terms=r.terms)
        print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
        if i%24==0:print(i,p,q,flush=True)

