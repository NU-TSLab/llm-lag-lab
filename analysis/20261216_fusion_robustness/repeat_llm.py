"""Repeat only the existing numerical-prompt LLM classification, five times."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import ipaddress
import json
from pathlib import Path
import socket
import sys
import time
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
from dotenv import dotenv_values
from core import HERE, ROOT, T, KEY, OLD, require, js, original_labels

ORIG=HERE.parent/'20261214_main_level_2'
sys.path[:0]=[str(ORIG),str(ROOT)]
from compare import prompt_parts

def setup():
    env=dotenv_values(ROOT/'.env'); url=env.get('LOCAL_LLM_BASE_URL','')
    peer=urlsplit(url)
    lab_tls=peer.scheme=='https' and peer.hostname=='spark.nu-tf-lab.jp'
    private=bool(peer.hostname and (peer.hostname.endswith('.local') or peer.hostname in ('localhost','127.0.0.1','::1')))
    if not (lab_tls or private) or requests.utils.get_environ_proxies(url) or not env.get('LOCAL_LLM_API_KEY'):
        raise ValueError('research_endpoint_not_configured')
    addresses=socket.getaddrinfo(peer.hostname,peer.port or (443 if lab_tls else 80),type=socket.SOCK_STREAM)
    if not addresses or not (lab_tls or all(ipaddress.ip_address(a[4][0]).is_private for a in addresses)):
        raise ValueError('research_endpoint_dns_check_failed')
    from gpt_state_generator_oss import GPTStateLLM
    from openwebui_client import OpenWebUIClient
    code,pattern,settings=prompt_parts()
    assert settings=={'model_name':'openai/gpt-oss-120b','max_tokens':256}
    llm=GPTStateLLM(**settings,client=OpenWebUIClient(base_url=url,api_key=env['LOCAL_LLM_API_KEY']))
    return llm,code,pattern

def main():
    require()
    ff=pd.read_csv(ORIG/'tables/original_features.csv').set_index(list(KEY.names),verify_integrity=True).loc[KEY]
    source=hashlib.sha256((ROOT/'main_level_2.py').read_text().encode()).hexdigest()
    earlier=json.loads((OLD/'llm_session.json').read_text())
    assert source==earlier['source_sha256'] and earlier['successes']==192
    assert np.isfinite(ff[['sentence','vocab']].to_numpy()).all() and len(original_labels())==192
    try:
        llm,code,pat=setup()
    except (OSError,ValueError) as e:
        js('llm_repeat_status.json',dict(status='not_run',reason=type(e).__name__,n_requests=0))
        print('Laboratory endpoint unavailable:',type(e).__name__,flush=True)
        return
    ids=[{'participant_id':p,'question_id':q} for p,q in KEY]
    prompts=[]
    for a,b in ff[['sentence','vocab']].itertuples(index=False,name=None):
        env={'sentence_difficulty_score':float(a),'specialized_vocab_difficulty':float(b)}
        exec(code,env);prompts.append(env['difficulty_prompt'])
    enc={'低':0,'中':1,'高':2}

    def one(i):
        t=time.monotonic()
        meta=ids[i]
        try:
            result=llm.generate_state(prompts[i]).strip()
        except Exception as e:
            r=getattr(e,'response',None)
            return dict(**meta,pred=None,parsed=None,error=type(e).__name__,
                        status_code=None if r is None else r.status_code,seconds=round(time.monotonic()-t,3))
        g=pat.search(result)
        return dict(**meta,pred=enc[g.group(1)] if g else 1,parsed=bool(g),error=None,
                    status_code=None,seconds=round(time.monotonic()-t,3))

    start=time.monotonic(); runs=[];n_requests=0
    pre=one(0);n_requests+=1
    if pre['error']:
        js('llm_repeat_status.json',dict(status='not_run',reason=pre['error'],status_code=pre['status_code'],n_requests=n_requests))
        print('Laboratory endpoint preflight failed:',pre['error'],pre['status_code'],flush=True)
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r in range(1,6):
            t=time.monotonic(); errors=0; fallback=0
            with (T/f'llm_run{r:02}.jsonl').open('x',encoding='utf-8') as out:
                rows=0
                def put(rec):
                    nonlocal errors,fallback,rows
                    out.write(json.dumps(rec,ensure_ascii=False)+'\n');out.flush()
                    rows+=1;errors+=rec['error'] is not None;fallback+=rec['parsed'] is False
                if r==1:put(pre)
                for record in pool.map(one,range(1 if r==1 else 0,192)):
                    n_requests+=1
                    put(record)
                    if rows%32==0:print(f'Run {r}/5: {rows}/192, errors={errors}',flush=True)
            runs.append(dict(run=r,successes=192-errors,errors=errors,format_fallback=fallback,seconds=round(time.monotonic()-t,1)))
    js('llm_repeat_status.json',dict(status='complete' if all(r['errors']==0 for r in runs) else 'partial',runs=runs,
                                     n_requests=n_requests,seconds=round(time.monotonic()-start,1),
                                     model='openai/gpt-oss-120b',source_sha256=source,workers=8))

if __name__=='__main__':main()
