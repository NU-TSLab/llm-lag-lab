from pathlib import Path
import ast,json,subprocess,hashlib
import psycopg2
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
src=ast.parse((ROOT/'20260803/理解度推定.py').read_text())
node=next(n for n in src.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DATABASE_URLS' for t in n.targets))
url=node.value.values[0].args[1].value
def connect():
 c=psycopg2.connect(url,connect_timeout=10,options='-c default_transaction_read_only=on -c statement_timeout=60000');c.set_session(readonly=True,autocommit=True);return c
def rows(c,sql,args=None):
 with c.cursor() as cur:
  cur.execute(sql,args);return [dict(zip([d.name for d in cur.description],r)) for r in cur.fetchall()]
if __name__=='__main__':
 c=connect();assert rows(c,'SHOW transaction_read_only')[0]['transaction_read_only']=='on'
 terms=rows(c,'SELECT * FROM technical_terms ORDER BY id')
 general=rows(c,'SELECT id,lemma,source,difficulty FROM vocab_difficulty WHERE lower(lemma) IN (SELECT lower(term) FROM technical_terms) ORDER BY id')
 schemas=rows(c,"SELECT table_name,column_name,data_type FROM information_schema.columns WHERE table_schema='public' ORDER BY table_name,ordinal_position")
 stats=rows(c,'SELECT lower(lemma) AS lemma,count(*) AS n,min(difficulty) AS low,max(difficulty) AS high FROM vocab_difficulty GROUP BY lower(lemma) HAVING min(difficulty)<=2 AND max(difficulty)>2 ORDER BY n DESC,lemma')
 for name,data in [('technical_terms_snapshot.json',terms),('general_matches_snapshot.json',general),('schema.json',schemas)]:
  (OUT/name).write_text(json.dumps(data,ensure_ascii=False,default=str),encoding='utf-8')
 pd.DataFrame(stats).to_csv(OUT/'ambiguous_general_lemmas.csv',index=False,encoding='utf-8-sig')
 g=pd.DataFrame(general);amb=g.groupby(g.lemma.str.lower()).difficulty.agg(['min','max','count']);amb=amb[(amb['min']<=2)&(amb['max']>2)]
 amb.to_csv(OUT/'ambiguous_technical_general_matches.csv',encoding='utf-8-sig')
 repeat=[]
 for term in amb.index[:12]:
  for k in range(8):
   r=rows(c,'SELECT id,source,difficulty FROM vocab_difficulty WHERE lower(lemma)=lower(%s) LIMIT 1',(term,))[0]
   repeat.append(dict(term=term,trial=k,**r))
 pd.DataFrame(repeat).to_csv(OUT/'unordered_lookup_repeats.csv',index=False,encoding='utf-8-sig')
 material=ROOT/'1_reading_material (1).pdf';txt=subprocess.check_output(['pdftotext','-layout',str(material),'-']).decode()
 (OUT/'reading_material_extracted.txt').write_text(txt,encoding='utf-8')
 summary=dict(technical_terms=len(terms),general_rows_matching_terms=len(general),ambiguous_general_lemmas=len(stats),ambiguous_terms=len(amb),pdf_sha256=hashlib.sha256(material.read_bytes()).hexdigest(),original_db_readonly=True)
 (OUT/'db_audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(summary);print(amb.head(30).to_string());print(pd.DataFrame(terms)[['term','frequency','difficulty','freq_level']].head(35).to_string(index=False));c.close()
