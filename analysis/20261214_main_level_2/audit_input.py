"""Check if evaluated answers exactly match any sentence in the application's DB."""
import json
import re
import unicodedata
from collections import Counter
from extract import OUT, match_transcripts, original, psycopg2
from common import COHORT

def normalized(s):
    return re.sub(r'[W_]+','',unicodedata.normalize('NFKC',s).casefold())

def main():
    _,_,_,ns=original(set())
    with psycopg2.connect(ns['PGVECTOR_CONNECTION_STRING'],options='-c default_transaction_read_only=on',connect_timeout=5) as db,db.cursor() as cur:
        cur.execute('SELECT difficulty, text FROM sentence_difficulty WHERE vector IS NOT NULL')
        refs=cur.fetchall()
    comp=Counter(normalized(v) for _,v in refs)
    sources=Counter(); exact=Counter();empty=0
    for i,p,q,a,h in match_transcripts():
        cohort=COHORT[i//6]
        src={'old20':'old20_human','new8':'added8_asr','added4':'new4_asr'}[cohort]
        sources[src]+=1
        text=(h if cohort=='old20' else a)
        if not text:empty+=1;continue
        exact[src]+=bool(comp[normalized(text)])
    with (OUT/'tables/input_audit_checked.json').open('x') as f:
        json.dump(dict(sentence_db_by_difficulty=Counter(k for k,_ in refs),normalized_exact_match=dict(exact),
                       transcript_sources=dict(sources),blank=empty,
                       limit='No identical normalized text does not establish that near matches or references have independent provenance.'),f,indent=2,ensure_ascii=False)

if __name__=='__main__':main()
