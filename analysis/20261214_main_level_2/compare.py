"""Controlled re-evaluation of the original application against the text LOPO."""
import argparse
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import socket
from urllib.parse import urlsplit
import sys

CODE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('MAIN_LEVEL2_OUT',str(CODE))).resolve()
assert OUT==CODE or CODE in OUT.parents
ROOT=CODE.parents[1]
sys.path[:0]=[str(ROOT),str(CODE.parent/'20261212_evidence2')]
import numpy as np
import pandas as pd
from common import D, IDS, Y, LABEL, PROB, S, transform, aggregate, lr
from sklearn.metrics import confusion_matrix, f1_score

T=OUT/'tables'
OLD=['sentence_score','vocabulary_score']
NAMES=['saved_LR','same_features_LR_vote','same_features_threshold','same_features_60_40','original_features_LR',
       'original_features_LR_vote','original_features_threshold','original_features_60_40','original_features_LLM','same_features_LLM']

def save(name,frame):
    pd.DataFrame(frame).to_csv(T/name,mode='x',index=False,encoding='utf-8-sig')

def json_new(path,d):
    with path.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)

def lo(raw,n):
    ps=[];ap=[];ws=[]
    for i in range(n):
        ans=np.arange(n*6)//6; tr=ans!=i
        z=transform(raw[:n*6],tr)[0]
        pp=lr().fit(z[tr],Y[ans[tr]]).predict_proba(z[~tr])
        p,w=aggregate(pp); ps.append(p);ap.append(pp);ws.append(w)
    return np.vstack(ps),np.vstack(ap),np.concatenate(ws)

def rules(x):
    ans={'threshold':[],'60_40':[]}
    for sent,voc in x:
        if not (np.isfinite(sent) and np.isfinite(voc)):a=b=-1
        else:
            sent=float(f'{sent:.2f}')
            a=0 if sent<=1.5 and 0<=voc<=1 else 2 if sent>2.4 or voc>=2 else 1
            score=.6*sent+.4*voc
            b=0 if score<1 else 1 if score<2 else 2
        ans['threshold'].append(a);ans['60_40'].append(b)
    return {k:np.array(v) for k,v in ans.items()}

def vote(r,n):
    vv=np.array([np.bincount(j[j>=0],minlength=3) for j in r[:n*6].reshape(n,6)])
    assert (vv.sum(1)>0).all()
    m=np.sum(vv==vv.max(1,keepdims=True),axis=1)>1
    p=np.where(m,1,vv.argmax(1))
    return p,vv,m

def prompt_parts():
    f=ROOT/'main_level_2.py'
    tree=ast.parse(f.read_text(),filename=str(f))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    loop=next(n for n in main.body if isinstance(n,ast.While))
    nodes={n.targets[0].id:n for n in loop.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    prompt=compile(ast.Module(body=[nodes['difficulty_info'],nodes['difficulty_prompt']],type_ignores=[]),str(f),'exec')
    pattern=nodes['match'].value.args[0]
    model=next(n for n in main.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='llm')
    return prompt,re.compile(ast.literal_eval(pattern)),{k.arg:ast.literal_eval(k.value) for k in model.value.keywords}

def infer():
    from dotenv import load_dotenv
    from gpt_state_generator_oss import GPTStateLLM
    load_dotenv(ROOT/'.env')
    endpoint=urlsplit(os.getenv('LOCAL_LLM_BASE_URL',''))
    allowed=endpoint.hostname and (endpoint.hostname.endswith('.local') or endpoint.hostname in ('localhost','127.0.0.1','::1'))
    if not allowed:
        json_new(T/'llm_status.json',dict(status='not run',reason='configured URL is not the local/intranet endpoint'))
        return
    try:socket.getaddrinfo(endpoint.hostname,endpoint.port)
    except OSError as exc:
        json_new(T/'llm_status.json',dict(status='not run',reason='configured intranet host did not resolve',error_type=type(exc).__name__,code=exc.errno))
        print('Configured intranet inference host did not resolve. Zero API calls.',flush=True);return
    orig=pd.read_csv(T/'original_features.csv')
    assert orig.participant_id.tolist()==D.participant_id.tolist() and orig.question_id.tolist()==D.question_id.tolist()
    body,pattern,k=prompt_parts()
    assert k['model_name']=='openai/gpt-oss-120b'
    llm=GPTStateLLM(**k)
    cache={}; out=[]
    for scheme,vals in [('original_features_LLM',orig[['sentence','vocab']].to_numpy()),('same_features_LLM',D[OLD].to_numpy(float))]:
        for i,(a,b) in enumerate(vals):
            msg=dict(model=scheme,participant_id=D.participant_id.iloc[i],question_id=D.question_id.iloc[i])
            if not (np.isfinite(a) and np.isfinite(b)):
                out.append(dict(**msg,pred=-1,parsed=None));continue
            # The evaluated prompt includes numeric difficulty only, never the transcript.
            ns={'sentence_difficulty_score':float(a),'specialized_vocab_difficulty':float(b)}
            exec(body,ns)
            t=ns['difficulty_prompt']
            key=(scheme,t)
            if key not in cache:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        response=llm.generate_state(t).strip()
                except Exception as exc:
                    json_new(T/'llm_status.json',dict(status='incomplete',reason=type(exc).__name__,completed_calls=len(cache),
                                                      completed_rows=len(out)))
                    return
                hit=pattern.search(response)
                cache[key]=(int(np.where(LABEL==hit.group(1))[0][0]),True) if hit else (1,False)
            lev,ok=cache[key]
            out.append(dict(**msg,pred=lev,parsed=ok))
    save('llm_answers.csv',out)
    json_new(T/'llm_status.json',dict(status='complete',n_calls=len(cache),n_rows=len(out),model=k['model_name'],
                                     note='One sample per identical numeric prompt and feature set; shared within scheme.'))

def evaluate(saved_only=False):
    cols=['participant_id','question_id']
    index=pd.MultiIndex.from_frame(D[cols])
    data={'same_features':D[OLD].to_numpy(float)}
    if not saved_only:
        od=pd.read_csv(T/'original_features.csv').set_index(cols,verify_integrity=True)
        ex=json.loads((T/'extraction.json').read_text())
        assert not ex['lookup_errors'] and od.index.equals(index)
        data['original_features']=od[['sentence','vocab']].to_numpy()
    predictions=[];summary=[];cmrows=[];answer=[]
    archive=pd.read_csv(CODE.parent/'20261214_person_level/tables/replay_people.csv')
    ar_ans=pd.read_csv(CODE.parent/'20261214_person_level/tables/replay_answers.csv')
    for n in (28,32):
        modes={}
        for label,x in data.items():
            p,ap,w=lo(x,n)
            k='saved_LR' if label=='same_features' else 'original_features_LR'
            if k=='saved_LR':
                s=archive.query('cohort_size==@n and model=="text2"').set_index('participant_id')
                a=ar_ans.query('cohort_size==@n and model=="text2"').set_index(cols)
                ix=pd.MultiIndex.from_frame(D.iloc[:n*6][cols])
                np.testing.assert_allclose(p,s.loc[IDS[:n],PROB],atol=1e-10,rtol=0)
                np.testing.assert_allclose(ap,a.loc[ix,PROB],atol=1e-10,rtol=0)
                np.testing.assert_allclose(w,a.loc[ix,'weight'],atol=1e-10,rtol=0)
                assert np.array_equal(p.argmax(1),s.loc[IDS[:n],'pred'])
            modes[k]=(p.argmax(1),p,None,np.zeros(n,bool))
            hard=np.where(np.isfinite(x[:n*6]).all(1),ap.argmax(1),-1)
            ys,v,m=vote(hard,n);modes[label+'_LR_vote']=(ys,None,v,m)
            for i,(pid,q) in enumerate(D.iloc[:n*6][cols].itertuples(index=False,name=None)):
                answer.append(dict(cohort_size=n,model=k,participant_id=pid,question_id=q,pred=int(ap[i].argmax()),
                                   weight=w[i],**dict(zip(PROB,ap[i]))))
            for rule,r in rules(x).items():
                k=label+'_'+rule; ys,v,m=vote(r,n)
                modes[k]=(ys,None,v,m)
                for i,(pid,q) in enumerate(D.iloc[:n*6][cols].itertuples(index=False,name=None)):
                    answer.append(dict(cohort_size=n,model=k,participant_id=pid,question_id=q,pred=int(r[i])))
        if not saved_only and (T/'llm_answers.csv').exists():
            g=pd.read_csv(T/'llm_answers.csv')
            for k,h in g.groupby('model'):
                assert pd.MultiIndex.from_frame(h[cols]).equals(index)
                ys,v,m=vote(h.pred.to_numpy(),n);modes[k]=(ys,None,v,m)
        ref=modes['saved_LR'][0]==Y[:n]
        for k in NAMES:
            if k not in modes:continue
            ys,p,v,m=modes[k]; ca=ys==Y[:n]; cm=confusion_matrix(Y[:n],ys,labels=[0,1,2])
            summary.append(dict(cohort_size=n,model=k,correct=ca.sum(),accuracy=ca.mean(),
                                mid_correct=cm[1,1],mid_true=cm[1].sum(),macro_f1=f1_score(Y[:n],ys,labels=[0,1,2],average='macro',zero_division=0),
                                ties=m.sum(),lost_from_saved_LR=(ref&~ca).sum(),gained_from_saved_LR=(~ref&ca).sum(),pred_mid=cm[:,1].sum()))
            for j,y in enumerate(LABEL):
                cmrows.append(dict(cohort_size=n,model=k,actual=y,**dict(zip(['pred_low','pred_mid','pred_high'],cm[j]))))
            for i in range(n):
                extra=dict(zip(PROB,p[i])) if p is not None else dict(zip(['votes_low','votes_mid','votes_high'],v[i]))
                predictions.append(dict(cohort_size=n,model=k,participant_id=IDS[i],score=S[i],truth=LABEL[Y[i]],
                                        prediction=LABEL[ys[i]],tie=m[i],**extra))
    pref='saved_input_only_' if saved_only else ''
    save(pref+'metrics.csv',summary); save(pref+'confusion.csv',cmrows); save(pref+'predictions.csv',predictions);save(pref+'answer_predictions.csv',answer)

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['infer','evaluate','saved-only']); a=pa.parse_args()
    if a.stage=='infer':infer()
    else:evaluate(a.stage=='saved-only')
