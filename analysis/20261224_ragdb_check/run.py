from pathlib import Path
import os,sys,json,hashlib,csv,ast,inspect,io,contextlib,functools,psycopg2
os.umask(0o077)
H=Path(__file__).resolve().parent;A=H.parent;ROOT=A.parent
sys.path.insert(0,str(ROOT))
import specialized_utils as su
def ro(*a,**kw):
    kw.update(options="-c default_transaction_read_only=on -c statement_timeout=60000",connect_timeout=6)
    c=conn(*a,**kw)
    with c.cursor() as cur:
        cur.execute("show transaction_read_only")
        assert cur.fetchone()[0]=='on'
    return c
conn=psycopg2.connect
psycopg2.connect=ro
import spacy,torch
from embedding_utils import PlamoEmbedder
torch.set_num_threads(5);torch.set_num_interop_threads(1);torch.manual_seed(42)
nlp=spacy.load('ja_ginza')
load=spacy.load
spacy.load=lambda m,*a,**kw:nlp if m=='ja_ginza' and not a and not kw else load(m,*a,**kw)
emb=PlamoEmbedder();emb.model.eval()
emb.encode=functools.lru_cache(maxsize=1500)(emb.encode)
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

questions=list(csv.DictReader((H/'questions.tsv').open(),delimiter='\t'))
assert len(questions)==46
with ro(su.PGVECTOR_CONNECTION_STRING) as db, db.cursor() as cur:
    cur.execute('select current_database()')
    assert cur.fetchone()[0]=='ragdb'
    cur.execute('select d.id,d.metadata_id,d.content,d.embedding,m.title from documents d join metadata m on d.metadata_id=m.id order by d.id')
    docs=cur.fetchall()
    vectors=torch.tensor([json.loads(r[3]) for r in docs],dtype=torch.float32)
    cur.execute('select term,freq_level,frequency from technical_terms')
    terms={r[0]:r[1:] for r in cur}
    print(len(terms),len(docs),flush=True)
    with (H/'responses.jsonl').open('x') as out:
        for i,r in enumerate(questions,1):
            q=r['質問'];f=r['確認語']
            log=[];buf=io.StringIO()
            cand=su.extract_named_entities(q)
            with contextlib.redirect_stdout(buf):score=predict(cand,emb)
            assert 'SQLエラー' not in buf.getvalue() and '_is_general_wordスキップ' not in buf.getvalue()
            assert all(t['matched_term'] in terms for t in log)
            for t in log:
                t['level']=terms[t['matched_term']][0]
                if t['kind']=='semantic':
                    cur.execute('select distinct difficulty from vocab_difficulty where lemma=%s order by 1',(t['matched_term'],))
                    t['levels']=[h[0] for h in cur]
            cos=torch.nn.functional.cosine_similarity(torch.tensor(emb.encode(q)).view(1,-1),vectors)
            top=[dict(id=docs[j][0],doc=docs[j][1],title=docs[j][4],similarity=round(float(cos[j]),7)) for j in cos.argsort(descending=True)[:3].tolist()]
            print(json.dumps(dict(i=i,**r,words=cand,trace=log,score=score,db=terms.get(f),top=top),ensure_ascii=False),file=out,flush=True)
            if i%5==0:print('OK',i,flush=True)

