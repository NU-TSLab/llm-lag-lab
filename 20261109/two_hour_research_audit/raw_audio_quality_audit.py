"""Read raw stereo files for channel cancellation/imbalance/saturation, without exclusions."""
from common import *
import soundfile as sf

def main():
    d=Data();source=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv');rows=[]
    for r in source.itertuples():
        x,sr=sf.read(r.path,dtype='float32',always_2d=True);xx=x.astype(np.float64);rms=np.sqrt(np.mean(xx**2,axis=0));mono=xx.mean(axis=1);mrms=float(np.sqrt(np.mean(mono**2)));strong=float(rms.max());weak=float(rms.min());corr=float(np.corrcoef(xx.T)[0,1]) if x.shape[1]==2 and min(rms)>0 else np.nan
        answer=np.flatnonzero(d.g['aidx']==r.recording);baseline=np.flatnonzero(d.g['nidx']==r.recording);ix=int(answer[0] if len(answer) else baseline[0]);kind='answer' if len(answer) else 'baseline'
        ratio=mrms/strong if strong else np.nan;imbalance=20*np.log10(max(weak,1e-15)/max(strong,1e-15));rail=(xx>=32767/32768)|(xx<=-1)
        saturated_run=0
        for channel in range(xx.shape[1]):
            spans=a.m.spans(rail[:,channel]);saturated_run=max(saturated_run,max((e-s for s,e in spans),default=0))
        rows.append(dict(recording=int(r.recording),participant_id=d.ids[d.who[ix]],cohort=d.frame.iloc[ix].cohort,kind=kind,question_id=(f'q{d.q[ix]+1}' if kind=='answer' else 'baseline'),
          sample_rate=sr,channels=x.shape[1],frames=len(x),duration_seconds=len(x)/sr,left_rms=float(rms[0]),right_rms=float(rms[1]) if len(rms)>1 else np.nan,
          mono_rms=mrms,interchannel_correlation=corr,mono_vs_stronger_ratio=ratio,weaker_vs_stronger_db=imbalance,near_rail_fraction=float(np.mean(abs(xx)>=.999)),
          exact_pcm_rail_fraction=float(rail.mean()),longest_rail_run_samples=int(saturated_run),flag_zero_energy=bool(strong==0),
          flag_mono_cancellation_20db=bool(strong>0 and ratio<.1),flag_channel_imbalance_20db=bool(imbalance< -20),flag_near_rail_fraction_0p1percent=bool(np.mean(abs(xx)>=.999)>.001)))
        if len(rows)%49==0:print('raw stereo quality checked',len(rows),flush=True)
    frame=pd.DataFrame(rows);csv_new('raw_quality/recordings.csv',frame);summary=[]
    for (cohort,kind),part in frame.groupby(['cohort','kind']):summary.append(dict(cohort=cohort,kind=kind,n_recordings=len(part),median_correlation=float(part.interchannel_correlation.median()),median_mono_ratio=float(part.mono_vs_stronger_ratio.median()),
        zero_energy=int(part.flag_zero_energy.sum()),mono_cancellation=int(part.flag_mono_cancellation_20db.sum()),channel_imbalance=int(part.flag_channel_imbalance_20db.sum()),near_rail_flag=int(part.flag_near_rail_fraction_0p1percent.sum()),median_rms=float(part.mono_rms.median())))
    csv_new('raw_quality/summary.csv',summary)
    flags=frame[['flag_zero_energy','flag_mono_cancellation_20db','flag_channel_imbalance_20db','flag_near_rail_fraction_0p1percent']].any(axis=1);csv_new('raw_quality/review_flags.csv',frame[flags])
    md_new('raw_quality/判断基準.md','全原音196本をsoundfileで読み取り、原ファイルに一切書き戻していない。左右相関、RMS比、モノラル平均時の打消し、PCM上限付近の割合を確認した。20dBを超えるチャンネル差やモノラル減衰は技術的点検の目安、near-rail0.1%超も警告に留め、理解度や精度で閾値を選んでいない。警告は自動除外条件でも、不良の確定でもない。上限近傍は正規化された音声でも生じるため、クリッピング確定とはしない。この点検で音質・発話検出・ASR・収録者の本人性すべてを保証するものではない。')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
