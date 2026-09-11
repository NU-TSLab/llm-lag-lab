"""Predict a single audio using the saved score-correlation logistic model."""
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import extract_ascoe_comprehensive_features as base
import extract_ascoe_supplemental_features as supplement
from analyze_audio_inputs_features import NamePattern

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('audio',type=Path)
    args=parser.parse_args()
    bundle=joblib.load(Path(__file__).resolve().parent/'score_correlation_logistic/final_logistic_model.joblib')
    base.PAT=NamePattern('input','answer',1)
    base.read_text=lambda path: ('','missing')
    row=base.extract(args.audio)
    row.update(supplement.extract(args.audio))
    row['jitter_frame_period_proxy']=row.pop('jitter_local')
    frame=pd.DataFrame([row]).replace([np.inf,-np.inf],np.nan)
    model=bundle['model'];prob=model.predict_proba(frame[bundle['features']])[0]
    print(json.dumps({'audio':str(args.audio),'predicted_label':str(model.classes_[prob.argmax()]),
        'probabilities':dict(zip(model.classes_,prob.tolist())), 'features':bundle['features'],
        'note':'Single-answer estimate of participant-level score class; probabilities are not independently calibrated.'},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
