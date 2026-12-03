"""Isolate the normal-voice correction without changing the trained classifier or answers."""
import argparse
from pathlib import Path
import json

from inspect_audio import HERE, INPUT, PEOPLE, init
import inspect_audio as ia
from evaluate_audio_transfer import CORE, Data, np, pd, prep, classify, aggregate, write


def main(out,features,results):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    d=Data();f=pd.read_csv(features/'音声特徴_全14録音.csv').sort_values(['pilot_id','question_id']);n=f[f.question_id.ne('normal')];g=f[f.question_id.eq('normal')].set_index('pilot_id')
    tr=d.rows(np.arange(28));assert len(tr)==168
    old=d.raw;ref=d.reference;target=d.coarse[d.who];new=n[CORE].to_numpy();normal=g.loc[n.pilot_id,CORE].to_numpy();floor=np.maximum(.1*np.median(np.abs(ref),axis=0),.001)
    comparators={'本人の通常音声':normal,'2名の基準音声を入れ替えた診断':g.loc[n.pilot_id.map({'N01':'N02','N02':'N01'}),CORE].to_numpy(),
                 '旧28名の基準音声中央値を両者に共通使用した診断':np.tile(np.median(ref,axis=0),(len(n),1))}
    init(out);x=ia.X;rows=[]
    for pid,stem in PEOPLE.items():
        path=INPUT/'normal'/f'{stem}_normal.wav';y,_=x.G['librosa'].load(path,sr=16000,mono=True);mid=len(y)//2
        for part,section in [('前半',y[:mid]),('後半',y[mid:])]:
            db=20*np.log10(x.G['librosa'].feature.rms(y=section,frame_length=512,hop_length=160,center=True)[0]+1e-10)
            a,b,c,v,e=x.segment(db,x.G['a'].WIN);rows.append(dict(baseline=part,pilot_id=pid,**dict(zip(CORE,v))))
    half=pd.DataFrame(rows)
    for part in ('前半','後半'):
        comparators[f'本人基準音声の{part}だけ']=half[half.baseline.eq(part)].set_index('pilot_id').loc[n.pilot_id,CORE].to_numpy()
    answer=[]
    for rule,nref in comparators.items():
        z,w,_=prep(old,ref,tr,d.slots,new=new,new_ref=nref,cols=[1,2],kind='relative',center=False)
        pr=classify(z,tr,target,w)
        a=(new-nref)/(np.abs(nref)+floor)
        for p,ii in n.groupby('pilot_id',sort=False).indices.items():
            ps,_=aggregate(pr[ii]);v=nref[ii[0]];answer.append(dict(pilot_id=p,baseline_rule=rule,normal_run_mean=v[1],normal_ratio=v[2],
                mean_relative_run=float(a[ii,1].mean()),mean_relative_ratio=float(a[ii,2].mean()),**ps))
    aa=pd.DataFrame(answer);oracle=pd.read_csv(results/'新規2名の予測.csv');oracle=oracle[(oracle.training=='旧28名')&oracle.method.str.startswith('主要')].set_index('pilot_id');got=aa[aa.baseline_rule.eq('本人の通常音声')].set_index('pilot_id')
    assert np.allclose(got[['p_low','p_middle','p_high']],oracle[['p_low','p_middle','p_high']])
    write(out,'基準音声だけ変更した推定.csv',aa);write(out,'基準音声の前後半の特徴.csv',half)
    (out/'検証.json').write_text(json.dumps(dict(baseline_input_only_perturbation=True,unchanged_answers_training_and_classifier=True,
        no_candidate_choice_by_new_score=True,swaps_are_counterfactual_only_not_deployment_options=True),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=HERE/'features');p.add_argument('--results',type=Path,default=HERE/'results');p.add_argument('--out',type=Path,default=HERE/'baseline_diagnostic');a=p.parse_args();main(a.out,a.features,a.results)
