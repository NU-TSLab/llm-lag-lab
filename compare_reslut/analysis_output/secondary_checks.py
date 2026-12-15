"""Record quality/overlap checks from locally generated tables, without changing inputs."""
from argparse import ArgumentParser
from pathlib import Path
import json
import pandas as pd

HERE = Path(__file__).resolve().parent
FEATURES = ['onset','run_mean','ratio','pause_mean','pause_max','long_pauses_per_min',
            'active_seconds','whole_ratio','duration']


def main(results):
    assert results.resolve().parent == HERE and results.is_dir()
    f = pd.read_csv(results/'原音_品質点検.csv')
    a = pd.read_csv(results/'特徴_回答別.csv')
    mapping = pd.read_csv(results/'音声ファイル対応_取扱注意.csv')
    join = ['id','condition','slot']
    a = a.merge(mapping,on=join,validate='one_to_one')
    clip = f.assign(clip=f.saturation_n>0).groupby(['id','slot']).clip.any()
    b = a.pivot(index=['id','slot'],columns='condition',values=FEATURES)
    diff = b.xs('difficult',axis=1,level=1)-b.xs('easy',axis=1,level=1)
    c=diff.loc[~clip]
    biggest=diff.onset.nlargest(4).rename('delta_onset').reset_index()
    targets=a.merge(biggest,on=['id','slot'],validate='many_to_one')
    targets=targets.sort_values(['delta_onset','condition'],ascending=[False,True])
    condition=f.groupby('condition').agg(
        min_duration=('duration','min'),max_duration=('duration','max'),
        median_duration=('duration','median'),median_rms_dbfs=('rms_dbfs','median'),
        n_saturation_files=('saturation_n',lambda x:int(sum(x>0)))).to_dict(orient='index')
    person=diff.groupby('id').mean()
    biggest_people=person.onset.nlargest(2)
    result=dict(keep_no_peak_saturation_pairs=int(len(c)),
       exclude_peak_saturation_pairs_mean_delta=c.groupby('id').mean().mean().to_dict(),
       onset_sensitivity_omit_two_largest_positive_id_mean_delta=float(person.loc[~person.index.isin(biggest_people.index),'onset'].mean()),
       onset_sensitivity_omit_two_largest_positive_ids=biggest_people.to_dict(), audio_quality_summary=condition)
    with (results/'品質の追加点検.json').open('x',encoding='utf-8') as file:
        json.dump(result,file,ensure_ascii=False,indent=2)
    targets[['id','condition','slot','source','onset','duration','first_run_seconds','delta_onset']].to_csv(
        results/'要聴取_発声待ち時間差が大きい4対.csv',mode='x',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path,nargs='?',default=HERE/'results')
    main(parser.parse_args().results)
