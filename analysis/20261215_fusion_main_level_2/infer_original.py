"""Run only the final numeric classifier from the current main_level_2.py."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import ipaddress
import io
import json
import os
from pathlib import Path
import socket
import sys
import time
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/'20261214_main_level_2'
sys.path[:0]=[str(ROOT),str(OLD)]
from compare import prompt_parts
from dotenv import dotenv_values
import pandas as pd
import requests

def main():
    # Pick the repo's paired URL and key; the shell can still carry yesterday's .local URL.
    env=dotenv_values(ROOT/'.env')
    url=env.get('LOCAL_LLM_BASE_URL','')
    peer=urlsplit(url)
    lab_tls=(peer.scheme=='https' and peer.hostname=='spark.nu-tf-lab.jp')
    lab_private=peer.hostname and (peer.hostname.endswith('.local') or peer.hostname in ('localhost','127.0.0.1','::1'))
    assert lab_tls or lab_private
    assert not requests.utils.get_environ_proxies(url), 'Intranet LLM must not be reached using an external proxy'
    match=socket.getaddrinfo(peer.hostname,peer.port or (443 if lab_tls else 80),type=socket.SOCK_STREAM)
    assert match and (lab_tls or all(ipaddress.ip_address(a[4][0]).is_private for a in match))
    f=pd.read_csv(OLD/'tables/original_features.csv')
    original=json.loads((OLD/'tables/extraction.json').read_text())
    expected=hashlib.sha256((ROOT/'main_level_2.py').read_text().encode()).hexdigest()
    assert expected==original['source_sha256'] and original['missing']==0 and not original['lookup_errors']
    assert len(f)==192 and not f.duplicated(['participant_id','question_id']).any()
    code,pat,settings=prompt_parts()
    assert settings=={'model_name':'openai/gpt-oss-120b','max_tokens':256}
    from gpt_state_generator_oss import GPTStateLLM
    from openwebui_client import OpenWebUIClient
    assert env.get('LOCAL_LLM_API_KEY')
    llm=GPTStateLLM(**settings,client=OpenWebUIClient(base_url=url,api_key=env['LOCAL_LLM_API_KEY']))
    classes={'低':0,'中':1,'高':2}
    def predict(r):
        scope={'sentence_difficulty_score':float(r.sentence),'specialized_vocab_difficulty':float(r.vocab)}
        exec(code,scope)
        # Only a generated numeric prompt, without text, ID, or target, goes to the API.
        start=time.monotonic()
        a=dict(participant_id=r.participant_id,question_id=r.question_id)
        try:
            v=llm.generate_state(scope['difficulty_prompt']).strip()
            g=pat.search(v)
            return dict(**a,pred=classes[g.group(1)] if g else 1,parsed=bool(g),seconds=round(time.monotonic()-start,3))
        except Exception as e:
            return dict(**a,error=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))
    rows=list(f.itertuples(index=False))
    t=HERE/'tables'
    work=t/'llm_progress.jsonl'
    passed=0;errors=0;start=time.monotonic();all_recs=[]
    with work.open('x',encoding='utf-8') as fjson:
        def add(v):
            nonlocal passed,errors
            print(json.dumps(v,ensure_ascii=False),file=fjson,flush=True)
            all_recs.append(v)
            if 'error' in v:errors+=1
            else:passed+=1
        # Check one actual numeric prompt before scheduling the remainder.
        add(predict(rows[0]))
        print('Exact LLM preflight:',passed,errors,flush=True)
        if passed:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i,v in enumerate(pool.map(predict,rows[1:]),2):
                    add(v)
                    if i%12==0:print('Exact LLM rows:',i,'of',len(rows),'errors:',errors,flush=True)
    if passed==192:
        pd.DataFrame(all_recs).to_csv(t/'llm_answers.csv',mode='x',index=False,encoding='utf-8-sig')
    with (t/'llm_session.json').open('x',encoding='utf-8') as file:
        json.dump(dict(successes=passed,errors=errors,format_fallback=sum(v.get('parsed') is False for v in all_recs),
                  seconds=round(time.monotonic()-start,1),model=settings['model_name'],source_sha256=expected,repo_endpoint=True,
                  error_info=[{k:v[k] for k in ('error','status')} for v in all_recs if 'error' in v]),file,indent=2)

if __name__=='__main__':main()
