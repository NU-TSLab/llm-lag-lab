from pathlib import Path
import os,sys,importlib.util,re,json,functools
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import pandas as pd
import psycopg2
spec=importlib.util.spec_from_file_location('old',ROOT/'20260803/理解度推定.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
repo=m.PerovskiteRepository.__new__(m.PerovskiteRepository)
repo.connection=psycopg2.connect(m.DATABASE_URLS['Perovskite_db'],connect_timeout=10,options='-c default_transaction_read_only=on -c statement_timeout=30000')
repo.connection.set_session(readonly=True,autocommit=True)
repo.embedder=m.PlamoEmbedder();repo.embedder.model.eval()
repo.embedder.encode=functools.lru_cache(maxsize=2000)(repo.embedder.encode)
def fallback(text):
    result=[]
    for candidate in re.split(r'[、。・,.\s/()［］\[\]{}「」『』【】…!:;?]+',text):
        term=re.sub(r'[^\wぁ-んァ-ン一-龥ー・]','',candidate).strip()
        if len(term)>=2 and term not in result:result.append(term)
    return result[:20]
m.term_candidates=fallback
d=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv')
out=[]
for i in [0,7,14]:
    r=d.iloc[i];v=repo.vocabulary_score(r.corrected_transcription)
    out.append(dict(audio_file=r.audio_file,old=r.vocabulary_score,fallback=v))
    print(out[-1],flush=True)
pd.DataFrame(out).to_csv(Path(__file__).parent/'vocab_fallback_check.csv',index=False)
repo.close()
