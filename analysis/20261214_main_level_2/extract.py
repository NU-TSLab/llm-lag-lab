"""Compute the original app features without starting RAG or writing original logs."""
import ast
import argparse
import contextlib
import functools
import hashlib
import json
from pathlib import Path
import os
import sys

CODE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('MAIN_LEVEL2_OUT',str(CODE))).resolve()
assert OUT==CODE or CODE in OUT.parents
ROOT=CODE.parents[1]
sys.path[:0]=[str(ROOT),str(CODE.parent/'20261212_evidence2')]
import numpy as np
import pandas as pd
import psycopg2
from content import match_transcripts
from common import COHORT

APP=ROOT/'main_level_2.py'

def original(only):
    src=APP.read_text(encoding='utf-8')
    tree=ast.parse(src,filename=str(APP))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in only]
    assert len(nodes)==len(only)
    ns={'psycopg2':psycopg2, 'PGVECTOR_CONNECTION_STRING':next(
        ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='PGVECTOR_CONNECTION_STRING')}
    return src,tree,nodes,ns

def main(shard=None):
    import spacy
    import torch
    import specialized_utils as su
    from embedding_utils import PlamoEmbedder
    torch.set_num_threads(4 if shard is not None else 6); torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    # Identical spaCy pipeline: the original code loads it for every answer.
    nlp=spacy.load('ja_ginza'); orig_spacy=spacy.load
    spacy.load=lambda m,*a,**kw: nlp if m=='ja_ginza' and not a and not kw else orig_spacy(m,*a,**kw)
    emb=PlamoEmbedder();emb.encode=functools.lru_cache(maxsize=5000)(emb.encode)
    text=list(match_transcripts())
    assert len(text)==192 and len({(x[1],x[2]) for x in text})==192
    n0='' if shard is None else f'_part{shard}'
    if shard is not None:text=text[48*shard:48*(shard+1)]
    src,tree,nodes,ns=original({'estimate_sentence_difficulty'})
    assert ns['PGVECTOR_CONNECTION_STRING']==su.PGVECTOR_CONNECTION_STRING
    ns['vec_literal']=su.vec_literal
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(APP),'exec'),ns)
    base_connect=psycopg2.connect
    psycopg2.connect=lambda dsn,*a,**kw:base_connect(dsn,*a,**kw,connect_timeout=5,
            options='-c default_transaction_read_only=on -c statement_timeout=20000')
    rows=[]
    with psycopg2.connect(ns['PGVECTOR_CONNECTION_STRING']) as db,db.cursor() as cur:
        cur.execute('SHOW transaction_read_only'); assert cur.fetchone()[0]=='on'
        sizes={}
        for table in ('sentence_difficulty','technical_terms','vocab_difficulty'):
            cur.execute('SELECT count(*) FROM '+table); sizes[table]=cur.fetchone()[0]
        cur.execute('SELECT column_name FROM information_schema.columns WHERE table_name=%s ORDER BY ordinal_position',('sentence_difficulty',))
        cols=[v[0] for v in cur]
    errors=[]
    io=__import__('io')
    for i,p,q,a,h in text:
        is_old20=COHORT[i//6]=='old20'
        if is_old20: assert h is not None
        t=h if is_old20 else a
        if t:
            b=io.StringIO()
            with contextlib.redirect_stdout(b):
                x=ns['estimate_sentence_difficulty'](t,emb)
                terms=su.extract_named_entities(t)
                y=su.get_specialized_difficulty_for_terms(terms,emb)
            err=[k for k in b.getvalue().splitlines() if 'SQLエラー' in k or '_is_general_wordスキップ' in k]
            if err:errors.append(dict(participant_id=p,question=q,n=len(err),type='original term lookup skipped'))
        else:x,y,terms=np.nan,np.nan,[]
        rows.append(dict(participant_id=p,question_id=q,sentence=x,vocab=y,terms=len(terms),source='human' if is_old20 else 'ASR',has_text=bool(t)))
        if len(rows)%12==0:print('extracted',shard,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(OUT/f'tables/original_features{n0}.csv',mode='x',index=False,encoding='utf-8-sig')
    with (OUT/f'tables/extraction{n0}.json').open('x') as f:
        json.dump(dict(rows=len(rows),missing=sum(not a['has_text'] for a in rows),
                       db_rows=sizes,sentence_columns=cols,lookup_errors=errors,
                       source_sha256=hashlib.sha256(src.encode()).hexdigest(),
                       specialized_sha256=hashlib.sha256((ROOT/'specialized_utils.py').read_bytes()).hexdigest(),
                       locale=os.environ.get('LANG')),f,ensure_ascii=False,indent=2)
    assert not errors,'Word lookup errors: investigate before comparing methods'

def merge():
    paths=[OUT/f'tables/original_features_part{i}.csv' for i in range(4)]
    totals=[json.loads((OUT/f'tables/extraction_part{i}.json').read_text()) for i in range(4)]
    assert all(j['rows']==48 and not j['lookup_errors'] for j in totals)
    fixed=['db_rows','sentence_columns','source_sha256','specialized_sha256']
    assert all(all(d[k]==totals[0][k] for k in fixed) for d in totals)
    z=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    expected=list(match_transcripts())
    assert list(z[['participant_id','question_id']].itertuples(index=False,name=None))==[(v[1],v[2]) for v in expected]
    assert z.source.value_counts().to_dict()=={'human':120,'ASR':72}
    assert (z.has_text==z.sentence.notna()).all() and (z.has_text==z.vocab.notna()).all()
    z.to_csv(OUT/'tables/original_features.csv',mode='x',index=False,encoding='utf-8-sig')
    ex=dict(totals[0],rows=len(z),missing=int((~z.has_text).sum()),n_parallel_shards=4)
    with (OUT/'tables/extraction.json').open('x') as f:json.dump(ex,f,ensure_ascii=False,indent=2)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=range(4));p.add_argument('--merge',action='store_true');a=p.parse_args()
    merge() if a.merge else main(a.shard)
