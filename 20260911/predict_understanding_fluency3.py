#!/usr/bin/env python3
"""Predict the score.csv class from one answer using the compact fluency model."""
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd
import extract_ascoe_comprehensive_features as base
from analyze_audio_inputs_features import NamePattern

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('audio',type=Path)
    args=parser.parse_args()
    bundle=joblib.load(ROOT/'theory_grounded_audio_features/fluency3_single_answer_model.joblib')
    base.PAT=NamePattern('input','answer',1)
    base.read_text=lambda path: ('','missing')
    row=base.extract(args.audio)
    frame=pd.DataFrame([row])
    probability=bundle['model'].predict_proba(frame[bundle['features']])[0]
    classes=bundle['model'].classes_
    print(json.dumps({'audio':str(args.audio),'predicted_label':str(classes[probability.argmax()]),
        'probabilities':dict(zip(classes,probability.tolist())),'features':bundle['features'],
        'evaluation_accuracy':0.5166666666666667,
        'note':'The target is the participant-level score.csv class; probabilities are not externally calibrated.'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
