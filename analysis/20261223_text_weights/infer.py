"""Research lab only. No participant text, IDs, scores or targets in API calls."""
import sys,os,json,hashlib,requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from dotenv import dotenv_values
os.umask(0o077)
here=Path(__file__).resolve().parent
old=here.parent/'20261214_main_level_2'
root=here.parents[1]
sys.path[:0]=[str(root),str(old)]
from compare import prompt_parts,pd
from gpt_state_generator_oss import GPTStateLLM
code,pat,settings=prompt_parts()
assert settings=={'model_name':'openai/gpt-oss-120b','max_tokens':256}
assert hashlib.sha256((root/'main_level_2.py').read_bytes()).hexdigest()==json.loads((old/'tables/extraction.json').read_text())['source_sha256']
env=dotenv_values(root/'.env')
url=env['LOCAL_LLM_BASE_URL'].rstrip('/')
assert urlsplit(url).hostname=='spark.nu-tf-lab.jp' and urlsplit(url).scheme=='https'
assert not requests.utils.get_environ_proxies(url) and env['LOCAL_LLM_API_KEY']
class Client:
    def chat_completion(self,model,messages,max_tokens,temperature):
        for k in (max_tokens,max(max_tokens*2,max_tokens+512)):
            r=requests.post(url+'/chat/completions',headers={'Authorization':'Bearer '+env['LOCAL_LLM_API_KEY']},
                json=dict(model=model,messages=messages,max_tokens=k,temperature=temperature,reasoning_effort='low',stream=False),
                timeout=(6,75),allow_redirects=False)
            r.raise_for_status()
            if r.status_code!=200: raise ValueError('response')
            val=r.json()['choices'][0]['message']['content']
            if val and val.strip():return val.strip()
        raise ValueError('empty')
llm=GPTStateLLM(**settings,client=Client())
x=pd.read_csv(old/'tables/original_features.csv')[['sentence','vocab']]
assert len(x)==192 and x.notna().all().all()
def infer(job):
    w,s,v=job
    d=dict(sentence_difficulty_score=s,specialized_vocab_difficulty=v)
    exec(code,d)
    a=d['difficulty_prompt']
    extra='文章難易度スコアを専門語彙難易度よりやや重めに考慮しつつ、総合的に判断してください。'
    assert a.count('6:4')==1 and a.count(extra)==1
    a=a.replace('6:4',f'{w}:{10-w}').replace(extra,'。上記の割合を考慮しつつ、総合的に判断してください。')
    try:
        m=pat.search(llm.generate_state(a))
        return dict(job=job,pred='低中高'.index(m.group(1)) if m else 1,parsed=bool(m))
    except Exception as e:
        return dict(job=job,error=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))
path=here/'calls.jsonl'
done={tuple(x['job']) for x in map(json.loads,path.read_text().splitlines()) if 'pred' in x} if path.exists() else set()
jobs=[(w,s,v) for w in [6,0,10,5,1,9,2,8,3,7,4] for s,v in x.drop_duplicates().itertuples(index=False,name=None) if (w,s,v) not in done]
if jobs:
    with path.open('a') as out:
        def log(rec):
            print(json.dumps(rec),file=out,flush=True)
            if 'error' in rec:print(rec['error'],rec['status'],flush=True)
        first=infer(jobs[0])
        log(first)
        if 'error' in first:sys.exit(1)
        print('Preflight OK; total pending',len(jobs)-1,flush=True)
        if '--probe' not in sys.argv:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i in range(1,len(jobs),96):
                    failures=0
                    for j,z in enumerate(pool.map(infer,jobs[i:i+96]),i+1):
                        log(z)
                        failures+=int('error' in z)
                        if j%48==0:print('processed:',j,flush=True)
                    if failures>=3:sys.exit(1)

