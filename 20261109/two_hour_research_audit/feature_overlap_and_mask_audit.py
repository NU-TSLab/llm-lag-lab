from common import *
from within_person_association import double_center
from scipy.stats import spearmanr

def main():
    d=Data();length=pd.read_csv(OUT/'text_length/input_features.csv');length=d.frame[['participant_id','question_id']].merge(length,on=['participant_id','question_id'],validate='one_to_one')
    x=np.log1p(d.S);y=np.log1p(length.character_count.to_numpy());within_x=double_center(x,d.who,d.q).ravel();within_y=double_center(y,d.who,d.q).ravel()
    json_new('verification/activity_character_overlap.json',dict(n_answers=168,n_people=28,pearson_log_activity_log_characters=float(np.corrcoef(x,y)[0,1]),spearman=float(spearmanr(x,y).statistic),
      within_person_question_pearson=float(np.corrcoef(within_x,within_y)[0,1]),warning='Overlap is not identity or a proof that audio contains no other information.'))
    rows=[]
    for recording,db in enumerate(d.g['db']):
        c=a.WIN;th=max(d.g['qlo'][recording]+c['alpha']*(d.g['qhi'][recording]-d.g['qlo'][recording]),d.g['peaks'][recording]-c['cap_db'])+c['shift_db'];raw=db>th
        for s,e in a.m.spans(raw):
            if e-s<round(c['min_speech_seconds']/.01):raw[s:e]=False
        z=np.load(ROOT/'20261107/vad_listening_audit/private'/f'recording_{recording:03d}.npz');n=min(len(raw),len(z['energy_unmerged']));difference=int(np.sum(raw[:n]!=z['energy_unmerged'][:n]))
        tail_active=int(raw[n:].sum()+z['energy_unmerged'][n:].sum());mask=z['energy'];runs=a.m.spans(mask);first,last=runs[0][0],runs[-1][1]
        measured=np.array([first*.01,np.mean([(e-s)*.01 for s,e in runs]),mask[first:last].mean()]);error=float(abs(measured-d.v[recording]).max())
        rows.append(dict(recording=recording,legacy_frames=len(raw),audit_frames=len(z['energy_unmerged']),overlapping_frame_differences=difference,extra_tail_active_frames=tail_active,three_feature_max_error=error))
    assert all(r['overlapping_frame_differences']==0 and r['extra_tail_active_frames']==0 and r['three_feature_max_error']<1e-10 for r in rows)
    csv_new('verification/energy_cache_compatibility.csv',rows)
    print('196 cached masks compatible; overlap correlations saved',flush=True)
if __name__=='__main__':main()
