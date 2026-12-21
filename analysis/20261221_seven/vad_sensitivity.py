from models import *
sys.path.insert(0,str(C/'analysis_output'))
import importlib.util
spec=importlib.util.spec_from_file_location('compare_vad',C/'analysis_output/analyze.py')
vadm=importlib.util.module_from_spec(spec)
spec.loader.exec_module(vadm)
d=get('vad').query('condition=="main"').reset_index(drop=True)
dbs=[np.load(H/'cache'/(h+'.npy')) for h in d.sha]
configs=pd.read_csv(R/'analysis/20261211_evidence/tables/vad243_a_vs_audio3.csv')
ixs=['RF','RPF','TL','TLR','L','F','P','R']
def case(row):
    v=pd.DataFrame([vadm.vad(b,row,t) for b,t in zip(dbs,d.duration)])
    x=raw(pd.concat([d[['id','condition','q']],v],axis=1))
    a,n=pairmat(x,'TLRPF')
    pred=[]
    for i,tr in enumerate(LOPO_TR):
        mask=trainmask(tr)
        z=transform(corr(a,n,tr),mask)[0]
        pred.append(np.stack([fit_fold(z,mask,[i],tuple('TLRPF'.index(f) for f in k))[0] for k in ixs]))
    rows=[]
    for mode in modes:
        r=codes(apply(np.stack(pred,axis=1),mode),mode)
        counts,f1=metric(Y,r)
        if mode=='audio':
            assert counts[2]==row['a_correct'] and counts[3]==row['ref_correct']
        rows.extend(dict(setting=row['setting'],mode=mode,key=k,correct=num,f1=f) for k,num,f in zip(ixs,counts,f1))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(9,mp_context=get_context('fork')) as pool:
        z=pd.DataFrame([t for row in pool.map(case,configs.to_dict('records')) for t in row])
    save('vad243',z)
    s=z.groupby(['mode','key']).correct.agg(['min','median','max',lambda a:sum(a>14),lambda a:sum(a==14)]).reset_index()
    s.columns=['mode','key','min','median','max','wins','ties']
    save('vad243_summary',s)
    print(s)
