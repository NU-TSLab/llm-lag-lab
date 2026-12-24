import os,sys,json,re,ast,itertools,hashlib,csv,requests
from pathlib import Path
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
from dotenv import dotenv_values
os.umask(0o077)
H=Path(__file__).resolve().parent
root=H.parents[1]
def grid():
    return [lo+hi for lo,hi in itertools.product([(150,100),(130,50),(160,140)],[(240,200),(160,150),(180,180)])]
def read(name):
    with (H.parent/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    assert sys.argv[1:] in ([],["--weighted"])
    weighted=sys.argv[1:]==["--weighted"]
    sys.path.insert(0,str(root))
    from gpt_state_generator_oss import GPTStateLLM
    path=root/'main_level_2.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((H.parent/'20261214_main_level_2/tables/extraction.json').read_text())['source_sha256']
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="main")
    loop=next(n for n in node.body if isinstance(n,ast.While))
    nodes={n.targets[0].id:n for n in loop.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    code=compile(ast.Module(body=[nodes['difficulty_info'],nodes['difficulty_prompt']],type_ignores=[]),str(path),'exec')
    pat=re.compile(ast.literal_eval(nodes['match'].value.args[0]))
    env=dotenv_values(root/'.env')
    url=env['LOCAL_LLM_BASE_URL'].rstrip('/')
    assert urlsplit(url).hostname=='spark.nu-tf-lab.jp' and urlsplit(url).scheme=='https'
    assert not requests.utils.get_environ_proxies(url) and env['LOCAL_LLM_API_KEY']
    class Client:
        def chat_completion(self,model,messages,max_tokens,temperature):
            for k in (max_tokens,max_tokens+512):
                r=requests.post(url+'/chat/completions',headers={'Authorization':'Bearer '+env['LOCAL_LLM_API_KEY']},
                    json=dict(model=model,messages=messages,max_tokens=k,temperature=temperature,reasoning_effort='low',stream=False),
                    timeout=(6,75),allow_redirects=False)
                r.raise_for_status()
                if r.status_code!=200: raise ValueError('response')
                val=r.json()['choices'][0]['message']['content']
                if val and val.strip():return val.strip()
            raise ValueError('empty')
    llm=GPTStateLLM(model_name='openai/gpt-oss-120b',max_tokens=256,client=Client())
    def infer(job):
        if weighted:
            lo,hi,s,v=job
        else:
            a,b,c,d,s,v=job
        env2=dict(sentence_difficulty_score=s/100,specialized_vocab_difficulty=v/100)
        exec(code,env2)
        z=original=env2["difficulty_prompt"]
        if weighted:
            x1,x2=lo/1000,hi/1000
            assert z.count('0~1なら低、1~2なら中、2~3なら高')==1
            z=z.replace('0~1なら低、1~2なら中、2~3なら高',f'0~{x1:g}なら低、{x1:g}~{x2:g}なら中、{x2:g}~3なら高')
        else:
            for old,new in [(' 1.5 以下',f' {a/100:g} 以下'),('0以上1以下',f'0以上{b/100:g}以下'),(' 2.4 より',f' {c/100:g} より'),('が 2 以上',f'が {d/100:g} 以上')]:
                assert z.count(old)==1
                z=z.replace(old,new)
            assert (original==z)==(job[:4]==grid()[0])
        try:
            m=pat.search(llm.generate_state(z))
            return dict(job=job,pred='低中高'.index(m.group(1)) if m else 1,parsed=bool(m))
        except Exception as e:
            return dict(job=job,error=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))
    x=read('20261214_main_level_2/tables/original_features.csv')
    u=sorted(set((round(100*float(r['sentence'])),round(100*float(r['vocab']))) for r in x))
    assert len(u)==95 and len(x)==192
    out=H/('weighted_calls.jsonl' if weighted else 'calls.jsonl')
    history=list(map(json.loads,out.read_text().splitlines())) if out.exists() else []
    done={tuple(r["job"]) for r in history if 'pred' in r}
    failed=[tuple(r["job"]) for r in history if 'error' in r]
    jobs=[cfg+pair for cfg in grid() for pair in u]
    if (H/'additional.json').exists():jobs.extend(tuple(z) for z in json.loads((H/'additional.json').read_text()))
    if weighted:
        jobs=[]
        for r in read(H.name+'/選択記録.csv'):
            if r["方式"]!="2":continue
            cfg=tuple(json.loads(r["設定"]))
            for item in x:
                if r["評価"] in ("全員",item["participant_id"]):
                    jobs.append(cfg+tuple(round(100*float(item[k])) for k in ("sentence","vocab")))
    jobs=[z for z in dict.fromkeys(jobs) if z not in done]
    jobs.sort(key=failed.count)
    if not jobs:return
    with out.open('a') as f:
        def log(r):
            print(json.dumps(r),file=f,flush=True)
            if 'error' in r:print(r['error'],r['status'],flush=True)
        r=infer(jobs[0]);log(r)
        if 'error' in r:sys.exit(1)
        print('preflight ok',len(jobs),flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(1,len(jobs),32):
                records=list(pool.map(infer,jobs[i:i+32]))
                for r in records:log(r)
                if sum('error' in r for r in records)>=3:sys.exit(1)
                if i%96==1:print(i+len(records),flush=True)
if __name__=='__main__':main()
