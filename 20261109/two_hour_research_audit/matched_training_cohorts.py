"""Same twelve old participants train both old-held8 and added8 tests. Descriptive repeats."""
from common import *

def main():
    d=Data();rng=np.random.default_rng(2026110904);rows=[];cases=[]
    families=['question_text','question_audio','question_fusion','question_fusion_temporal5'];ev=Evaluator(d,d.y)
    for repeat in range(200):
        train=tuple(sorted(rng.choice(d.old,12,replace=False)));held=tuple(p for p in d.old if p not in train)
        for family in families:
            for group,test in [('old_held8',held),('added8',tuple(d.new))]:
                ix=d.rows(test);p=ev.prob(train,test,family,0);mm=metric(d.y[ix],p.argmax(1))
                rows.append(dict(repeat=repeat+1,family=family,test_group=group,train_people=';'.join(d.ids[i] for i in train),**mm))
                for j,index in enumerate(ix):cases.append(dict(repeat=repeat+1,family=family,test_group=group,participant_id=d.ids[d.who[index]],question_id=f'q{d.q[index]+1}',truth=LABELS[d.y[index]],predicted=LABELS[p[j].argmax()]))
        if (repeat+1)%50==0:print('same-training cohort comparison',repeat+1,flush=True)
    frame=pd.DataFrame(rows);csv_new('matched_training/metrics.csv',frame);csv_new('matched_training/predictions.csv',cases)
    summary=frame.groupby(['family','test_group']).agg(accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),f1_mean=('macro_f1','mean'),balanced_accuracy_mean=('balanced_accuracy','mean')).reset_index()
    csv_new('matched_training/summary.csv',summary)
    md_new('matched_training/注意事項.md','200回それぞれ旧20名から12名を無作為に学習へ選び、その同じ学習モデルを残り旧8名と追加8名へ適用した。C=.1・balancedを全て固定。質問差補正・欠損補完・尺度化は12名内だけで実施。繰返しで同一人物を再利用しているため200回を独立標本とは扱わない。得点分布・内容ラベル分布は完全一致ではなく、Balanced Accuracyも併記する。この比較は学習人数差を除いた群間診断であり群差の原因確定ではない。')
    print(summary.to_string(index=False))
if __name__=='__main__':main()
