"""Diagnostic inclusion of baseline onset; not a validated correction for that latency."""
from common import *
from experiment import Experiment
def main():
    e=Experiment();rows=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for train,test in splits(e.meta,scope):
            for mode in ['audio','fusion']:
                p,_=e.infer(train,test,'separate_all',mode)
                rows.extend(probrows(scope,'diagnostic_'+mode+'_separate_all',sorted(test),p,e.meta))
    save(rows,OUT/'step2/supplement_all_baseline_predictions.csv')
    save(summarize(pd.DataFrame(rows)),OUT/'step2/supplement_all_baseline_metrics.csv')
if __name__=='__main__':main()
