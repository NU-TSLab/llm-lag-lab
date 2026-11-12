"""Train-fold PCA linear probes of frozen WavLM features, raw vs baseline difference."""
from research import *
from methods import MethodStudy,CONFIG
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

VIEWS=['wavlm_raw3','wavlm_diff3','text_wavlm_raw3','text_wavlm_diff3',
       'fusion_wavlm_diff3','text_wavlm_diff5','fusion_wavlm_diff5']
METHODS=['lr_mean','svc_mean']


class SSLStudy(MethodStudy):
    def __init__(self):
        super().__init__()
        z=np.load(OUT/'ssl/recording_embeddings.npz')['embeddings']
        assert z.shape==(196,768)
        aidx,nidx=self.d.g['aidx'],self.d.g['nidx']
        self.recordings=z
        self.means={}
        for kind,emb in [('raw',z[aidx]),('diff',z[aidx]-z[nidx])]:
            self.means[kind]=np.array([emb[self.d.person_rows[p]].mean(0) for p in range(28)])
        self.pcacache={};self.explained=[]
    def matrix(self,train,family):
        if family in ['text','audio','fusion']:return super().matrix(train,family)
        key=(tuple(sorted(train)),family)
        if key not in self.matrices:
            kind='raw' if '_raw' in family else 'diff';dim=int(family[-1]);pkey=(tuple(sorted(train)),kind)
            if pkey not in self.pcacache:
                x=self.means[kind];tr=list(train)
                # Mean-center only before PCA; scale low-dimensional scores after projection.
                pca=PCA(n_components=5,svd_solver='full').fit(x[tr])
                self.pcacache[pkey]=pca.transform(x)
                self.explained.append(dict(train_people=';'.join(self.d.ids[p] for p in train),kind=kind,
                    variance_first3=float(pca.explained_variance_ratio_[:3].sum()),variance_first5=float(pca.explained_variance_ratio_.sum())))
            x=self.pcacache[pkey][:,:dim]
            if family.startswith('text_'):
                original=self.d.inputs(train,'text');m=np.array([original[self.d.person_rows[p]].mean(0) for p in range(28)])
                x=np.c_[m,x]
            elif family.startswith('fusion_'):
                original=self.d.inputs(train,'fusion');m=np.array([original[self.d.person_rows[p]].mean(0) for p in range(28)])
                x=np.c_[m,x]
            self.matrices[key]=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x[list(train)]).transform(x)
        return self.matrices[key]


def main():
    s=SSLStudy();rows=[];choices=[];inner=[];start=time.monotonic()
    json_new('ssl/comparison_protocol.json',dict(views=VIEWS,methods=METHODS,PCA_components=[3,5],
        PCA_fit='training participant means only, no labels; test person baseline as available unlabeled input',
        normalization='mean-centering before PCA, training-person RobustScaler after projection',
        difference='Answer embedding minus same-person baseline embedding; not a relative ratio',
        main_target='person P',no_finetuning=True,selection='training-person LOPO MacroF1',
        warning='Frozen latent speech representations can encode speaker/channel/content; component importance is not a phonetic or knowledge measurement.'))
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(s.d.splits(scope)):
            for family in VIEWS:
                for method in METHODS:
                    best,scores=s.choose(train,family,method)
                    inner.extend(dict(scope=scope,fold=fold,family=family,method=method,**{k:v for k,v in r.items() if k!='rank'}) for r in scores)
                    choices.append(dict(scope=scope,fold=fold,family=family,method=method,config=best['config'],
                        train_people=';'.join(s.d.ids[p] for p in train),test_people=';'.join(s.d.ids[p] for p in test)))
                    for stage,config in [('fixed',0),('nested',best['config'])]:
                        out=s.predict(train,family,method,config)
                        for person in test:
                            pp=out['p'][person]
                            rows.append(dict(scope=scope,stage=stage,family=family,method=method,
                                participant_id=s.d.ids[person],cohort=s.d.cohort[person],truth=LABELS[s.y[person]],
                                predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2],config=config))
            if (fold+1)%7==0 or scope=='old20_to_new8':print('SSL trial',scope,fold+1,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);metrics=[]
    for key,z in f.groupby(['scope','stage','family','method']):metrics.append(dict(zip(['scope','stage','family','method'],key),
        **metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('ssl/predictions.csv',rows);csv_new('ssl/metrics.csv',metrics);csv_new('ssl/choices.csv',choices)
    csv_new('ssl/inner_scores.csv',inner);csv_new('ssl/PCA_variance.csv',s.explained)
    json_new('ssl/comparison_validation.json',dict(seconds=time.monotonic()-start,fits=s.fits,
        training_only_PCA_scaling=True,original_files_changed=False,latent_dimensions=768))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8' and stage=='nested'")
        [['family','method','correct','macro_f1']].to_string(index=False),flush=True)


if __name__=='__main__':main()
