"""Apply user's clarified single feature: internal speech ratio, preserving preliminary outputs."""
from run import *


def main():
    d=Data();old=np.load(HERE/'LOPO28_predictions.npz');out={k:old[k] for k in old.files}
    from experiment import a
    j=list(a.r.F).index('internal_speech_ratio');fits=0
    for b,te in enumerate(out['test_people']):
        assert len(te)==1
        tr=tuple(i for i in range(28) if i not in te);trrows=d.rows(tr);terows=d.person_rows[int(te[0])]
        text=d.matrix(tr,'text');audio=d.matrix(tr,'audio');xxs=[audio[:,[j]],np.c_[text,audio[:,[j]]]]
        for s in range(3):
            for f,xx in zip([3,4],xxs):
                raw,ok,nit,present=predict_model(xx,trrows,terows,out['all_labels'][b,s],d.who)
                assert ok;out['probabilities'][b,s,f]=aggregate_batch(raw,1);fits+=1
        d.matrices.clear()
    with new_path('LOPO28_predictions_ratio_final.npz').open('xb') as f:np.savez_compressed(f,**out)
    protocol=json.loads((HERE/'protocol.json').read_text());protocol.update(single_feature='internal_speech_ratio',
        user_clarification='User explicitly selected internal speech ratio; continuous-time preliminary outputs retained but not main results',
        primary_files=['LOPO28_predictions_ratio_final.npz','holdout22_6_predictions_ratio_final.npz'])
    json_new('protocol_final.json',protocol)
    json_new('validation_lopo_ratio_final.json',dict(new_fits=fits,all_converged=True,primary_single_feature='internal_speech_ratio',
        unchanged_three_feature_probabilities=True))
    print('Final ratio-only LOPO completed',fits,flush=True)


if __name__=='__main__':main()
