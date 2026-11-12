"""Literature-motivated semantic-vs-length controls on the same person target P."""
from research import *
from methods import MethodStudy, CONFIG


FAMILIES=['difficulty','length','semantic','difficulty_semantic','length_audio','semantic_audio','difficulty_semantic_audio']
METHODS=['lr_mean','bag_kernel']


class SemanticData(FollowData):
    def __init__(self):
        super().__init__()
        f=pd.read_csv(OUT/'semantic/answer_features.csv')
        assert list(zip(f.participant_id,f.question_id))==list(zip(self.frame.participant_id,self.frame.question_id))
        self.semantic=f[['reference_similarity','concept_coverage','no_answer','log_characters']].to_numpy(float)
        self.length=f[['no_answer','log_characters']].to_numpy(float)
    def inputs(self,train,family):
        if family=='difficulty':return self.text
        if family=='length':return self.length
        if family=='semantic':return self.semantic
        if family=='difficulty_semantic':return np.c_[self.text,self.semantic]
        core=super().inputs(train,'audio')
        if family=='length_audio':return np.c_[self.length,core]
        if family=='semantic_audio':return np.c_[self.semantic,core]
        if family=='difficulty_semantic_audio':return np.c_[self.text,self.semantic,core]
        return super().inputs(train,family)


class SemanticStudy(MethodStudy):
    def __init__(self):
        super().__init__()
        self.d=SemanticData()
        self.e=Engine(self.d)


def main():
    s=SemanticStudy();rows=[];choices=[];inner=[];start=time.monotonic()
    json_new('semantic/comparison_protocol.json',dict(families=FAMILIES,methods=METHODS,
        semantic_columns=['reference_similarity','concept_coverage','no_answer','log_characters'],
        length_columns=['no_answer','log_characters'],
        hypothesis='Response relevance/content coverage may add information absent from difficulty scores; audio must beat an identical strengthened text model.',
        main_target='Original person P, no Q label in input',references_fixed_before_new8_collection=True,
        caveat='Patterns were previously developed using old20 answers; exploration history remains. No language-model correctness oracle.'))
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(s.d.splits(scope)):
            for family in FAMILIES:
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
            if (fold+1)%7==0 or scope=='old20_to_new8':
                print('semantic trial',scope,fold+1,'fits',s.fits,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);metrics=[]
    for key,z in f.groupby(['scope','stage','family','method']):
        metrics.append(dict(zip(['scope','stage','family','method'],key),**metric([LABELS.index(x) for x in z.truth],
            [LABELS.index(x) for x in z.predicted])))
    csv_new('semantic/predictions.csv',rows);csv_new('semantic/metrics.csv',metrics)
    csv_new('semantic/choices.csv',choices);csv_new('semantic/inner_scores.csv',inner)
    json_new('semantic/comparison_validation.json',dict(seconds=time.monotonic()-start,fits=s.fits,
        added_grade_labels=False,subject_disjoint=True,training_only_preprocessing=True))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8' and stage=='nested'")
        [['family','method','correct','macro_f1']].to_string(index=False),flush=True)


if __name__=='__main__':main()
