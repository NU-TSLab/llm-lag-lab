"""既存VAD区間を再利用し、連続発話・内部ポーズの分布を抽出する。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'20261022/onset_fluency_validation';sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
import model_utils as m

def values(first,span,pauses):
    """活動と無音が交互というVAD定義から活動区間を復元する。秒単位。"""
    a=sorted([(float(x.start),float(x.end)) for x in pauses.itertuples()],key=lambda x:x[0]);last=first+span
    runs=[];cursor=first
    for start,end in a:
        assert start>=cursor-1e-7 and end>start
        runs.append((cursor,start));cursor=end
    runs.append((cursor,last))
    r=np.asarray([max(0,b-a) for a,b in runs],float)
    p=np.asarray([b-a for a,b in a],float)
    n=len(p);s=float(r.sum());pt=float(p.sum())
    assert abs((s+pt)-span)<1e-6 and len(r)==n+1
    long_idx=np.flatnonzero(p>=1.0);post=[];post_run=[];before=[]
    for j in long_idx:
        end=a[j][1];stop=end+2
        if last-end<2:continue
        post.append(sum(max(0,min(stop,re)-max(end,rs)) for rs,re in runs)/(stop-end))
        post_run.append(r[j+1]);before.append(r[j])
    early=sum(max(0,min(end,first+3)-max(start,first)) for start,end in a)
    def cv(x):return float(np.std(x)/np.mean(x)) if len(x)>1 and np.mean(x)>0 else np.nan
    return dict(S=s,P=pt,N=n,run_count=n+1,run_mean=float(r.mean()),run_median=float(np.median(r)),run_max=float(r.max()),run_sd=float(r.std()),run_cv=cv(r),
        pause_mean=float(p.mean()) if n else 0.,pause_median=float(np.median(p)) if n else np.nan,pause_max=float(p.max()) if n else np.nan,
        pause_sd=float(p.std()) if n else np.nan,pause_cv=cv(p),pause_ge_05_fraction=float((p>=.5).mean()) if n else np.nan,
        pause_ge_1_fraction=float((p>=1).mean()) if n else np.nan,pause_ge_2_fraction=float((p>=2).mean()) if n else np.nan,
        long_pause_count=len(long_idx),post2_speech_ratio=float(np.mean(post)) if post else np.nan,
        post_run_median=float(np.median(post_run)) if post else np.nan,post_vs_pre_run=float(np.median(np.asarray(post_run)-np.asarray(before))) if post else np.nan,
        post_2s_coverage=len(post),early_pause_seconds=early,later_pause_seconds=pt-early,
        pause_per_minute=n*60/span,early_pause_fraction=early/pt if pt>0 else np.nan)

def main():
    base=pd.read_csv(SOURCE/'answer_features_168.csv');pauses=pd.read_csv(SOURCE/'pause_segments.csv')
    buckets={key:g for key,g in pauses.groupby(['participant_id','question_id'])}
    rows=[]
    for _,r in base.iterrows():
        key=(r.participant_id,r.question_id);v=values(float(r.response_onset_latency_seconds),float(r.span),buckets.get(key,pauses.iloc[:0]))
        assert abs(v['run_mean']-r.continuous_speech_mean_seconds)<1e-7
        assert abs(v['S']-r.active_total)<1e-7
        assert abs(v['P']-r.pause_total)<1e-7
        assert abs(v['pause_mean']-r.pause_mean)<1e-7
        assert abs(v['S']/(v['S']+v['P'])-r.internal_speech_ratio)<1e-7
        rows.append(dict(participant_id=r.participant_id,question_id=r.question_id,cohort=r.cohort,true_label=r.true_label,test_score=r.test_score,
            response_onset_latency_seconds=r.response_onset_latency_seconds,internal_speech_ratio=r.internal_speech_ratio,
            continuous_speech_mean_seconds=r.continuous_speech_mean_seconds,
            span=r.span,duration=r.duration,articulation_rate=r.articulation_rate,repeat_rate=r.repeat_rate,filler_rate=r.filler_rate,**v))
    d=pd.DataFrame(rows)
    assert len(d)==168 and d[['participant_id','question_id']].duplicated().sum()==0
    d.to_csv(OUT/'answer_features_168.csv',index=False,encoding='utf-8-sig')
    exact=pd.DataFrame([dict(participant_id=r.participant_id,question_id=r.question_id,S=r.S,P=r.P,N=r.N,
        error_run_mean=r.run_mean-r.S/(r.N+1),error_ratio=r.internal_speech_ratio-r.S/(r.S+r.P),
        error_pause_mean=(r.pause_mean-r.P/r.N) if r.N else np.nan,
        error_ratio_from_means=(r.internal_speech_ratio-r.run_mean*(r.N+1)/(r.run_mean*(r.N+1)+r.pause_mean*r.N)) if r.N else np.nan)
        for r in d.itertuples()]);exact.to_csv(OUT/'mathematical_identity_checks.csv',index=False,encoding='utf-8-sig')
    assert exact[['error_run_mean','error_ratio','error_pause_mean','error_ratio_from_means']].abs().max().max()<1e-7
    meta=dict(sources=[str(SOURCE/'answer_features_168.csv'),str(SOURCE/'pause_segments.csv')],source_hashes={name:m.sha256(SOURCE/name) for name in ['answer_features_168.csv','pause_segments.csv']},
      count=len(d),no_pause_count=int((d.N==0).sum()),long_pause_answers=int((d.long_pause_count>0).sum()),post_2s_coverage_answers=int((d.post_2s_coverage>0).sum()),formula_max_error=float(exact[['error_run_mean','error_ratio','error_pause_mean','error_ratio_from_means']].abs().max().max()))
    (OUT/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(meta)
if __name__=='__main__':main()
