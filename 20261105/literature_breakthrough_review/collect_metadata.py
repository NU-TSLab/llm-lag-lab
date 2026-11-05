"""Paced public bibliographic screening during a >=1h literature-review window.
Only public topic strings are sent. No research participant/audio/text data.
This collects metadata; it does NOT claim each returned paper has been read.
"""
from pathlib import Path
import argparse,json,time,datetime,urllib.request,urllib.parse,xml.etree.ElementTree as ET
O=Path(__file__).resolve().parent
QUERIES=[
 'spoken knowledge assessment prosody content comprehension',
 'native language factual knowledge speech hesitation uncertainty',
 'spoken tutorial dialogue uncertainty acoustic lexical features',
 'speech topic familiarity articulation pause location',
 'utterance fluency mid clause end clause knowledge processing',
 'speech expertise technical terminology local prosody',
 'rubric guided speech language model assessment 2026',
 'session level spoken assessment foundation model multi target',
 'speech assessment construct validity content fluency',
 'Japanese spoken answer knowledge assessment',
 'multimodal negative transfer small sample unimodal baseline',
 'multimodal learning modality competition gradient blending',
 'multimodal residual learning boosting tabular',
 'quality aware multimodal fusion confidence reliability',
 'multimodal uncertainty fusion distribution shift',
 'multimodal fusion low quality data 2026',
 'multimodal modality imbalance sample level teacher student',
 'multimodal classification calibrated modality reliability',
 'small data multimodal classification Bayesian shrinkage',
 'multimodal negative transfer conditional mutual information',
 'speech self supervised intermediate layer pooling prosody assessment',
 'speech representation speaker invariant emotion linguistic disentanglement',
 'Japanese multilingual speech prosody representation benchmark',
 'speech fluency representation length content disentanglement',
 'speech word level local uncertainty hesitation detection',
 'forced alignment Japanese spontaneous speech disfluency',
 'voice activity detection respiration breath noise evaluation',
 'speech rate pause measurement threshold validation',
 'speech acoustic test retest reliability normalization',
 'speaker baseline normalization covariate residualization',
 'domain generalization small data label shift calibration',
 'group distributionally robust optimization small sample',
 'CORAL domain adaptation label shift negative transfer',
 'tabular covariate shift conformal risk control',
 'learning to defer multiple experts calibration shift',
 'selective multimodal prediction safe fusion',
 'safe semi supervised learning negative transfer baseline',
 'classifier combination conditional reliability small sample',
 'multimodal missing not at random quality selection',
 'batch harmonization predictive information leakage',
 'automated short answer grading scientific conceptual understanding',
 'rubric guided short answer scoring uncertainty 2026',
 'question aware answer assessment natural language inference',
 'student answer contradiction concept relation scoring',
 'short answer grading language model Japanese calibration',
 'automated assessment label noise multiple raters',
 'item response theory oral response assessment audio',
 'Rasch model small sample educational measurement',
 'multilevel model within between person speech fluency',
 'ecological fallacy participant labels utterance classification',
 'weakly supervised multiple instance learning student assessment',
 'multiple instance learning bag label assumptions ordinal',
 'Deep Sets attention multiple instance small sample',
 'ordinal classification soft labels label distribution learning',
 'knowledge score regression discretization loss information',
 'test score uncertainty classification latent variable',
 'cross validation winner curse small sample validation',
 'nested cross validation group bootstrap uncertainty assessment',
 'permutation test multimodal added predictive value conditional',
 'independent external validation small sample learning curves'
]
def fetch(query):
    # Crossref is a public DOI metadata registry, not a ranking of scientific quality.
    params=urllib.parse.urlencode(dict(query=query,rows=6,filter='until-pub-date:2026-11-05',sort='relevance',select='DOI,title,author,published,created,container-title,URL,type,abstract'))
    req=urllib.request.Request('https://api.crossref.org/works?'+params,headers={'User-Agent':'LocalResearchLiteratureReview/1.0 (public metadata only)'})
    with urllib.request.urlopen(req,timeout=25) as f:data=json.load(f)
    return data['message']['items']
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--interval',type=float,default=60);args=parser.parse_args()
    started=time.monotonic();startutc=datetime.datetime.now(datetime.timezone.utc).isoformat();count=0;success=0;seen=set()
    path=O/'public_metadata_screening.jsonl'
    if path.exists():raise RuntimeError('Refuse to overwrite previous screening log')
    for i,query in enumerate(QUERIES):
        # Deliberately spaced requests: collect while main agent reads and critiques papers.
        wait=started+i*args.interval-time.monotonic()
        if wait>0:time.sleep(wait)
        try:
            items=fetch(query);success+=1
            for item in items:seen.add(item.get('DOI',''))
            record=dict(query_number=i+1,query=query,items=items,status='ok')
        except Exception as e:record=dict(query_number=i+1,query=query,status='error',error=str(e))
        record.update(elapsed_seconds=time.monotonic()-started,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        count+=1;progress=dict(start_utc=startutc,queries_completed=count,total_queries=len(QUERIES),successful_queries=success,unique_doi_candidates=len(seen),seconds=time.monotonic()-started,last_query=query)
        (O/'metadata_progress.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in progress.items() if k!='start_utc'},ensure_ascii=False),flush=True)
    (O/'metadata_completed.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
