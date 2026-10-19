"""ローカルの単体・保存モデル検証。追加学習・DB・外部送信なし。"""
from pathlib import Path
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from model_utils import AUDIO,MODES,LABELS,extract_audio,aggregate,fit_preprocessor,transform,predict_frame
from predict import validate_manifest

HERE=Path(__file__).resolve().parent

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=pd.read_csv(HERE/'artifacts/training_features_120.csv')
        cls.manifest=pd.read_csv(HERE/'artifacts/existing_data_manifest.csv').iloc[:6].copy()

    def test_two_saved_models(self):
        for mode in MODES:
            b=joblib.load(HERE/f'artifacts/{mode}_model.joblib')
            p=predict_frame(b,self.data)
            self.assertEqual(p.shape,(120,3))
            np.testing.assert_allclose(p.sum(axis=1),1)
            self.assertTrue(np.isfinite(p).all())
            self.assertEqual(b['pipeline'].n_features_in_,3 if mode=='audio' else 5)

    def test_probability_label_order(self):
        b=joblib.load(HERE/'artifacts/text_audio_model.joblib')
        p=predict_frame(b,self.data)
        x=transform(self.data,b['preprocessor'],'text_audio')
        np.testing.assert_array_equal(LABELS[p.argmax(1)],b['pipeline'].predict(x))

    def test_aggregation(self):
        p=np.array([[.8,.1,.1],[.4,.3,.3]])
        np.testing.assert_allclose(aggregate(p),np.average(p,axis=0,weights=[.7,.1]))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):validate_manifest(pd.concat([self.manifest,self.manifest]),['audio'],'perovskite','training')

    def test_missing_score_rejected_only_for_fusion(self):
        d=self.manifest.drop(columns=['sentence_score','vocabulary_score'])
        validate_manifest(d,['audio'],'perovskite','training')
        with self.assertRaises(ValueError):validate_manifest(d,['text_audio'],'perovskite','training')

    def test_infinite_text_rejected(self):
        d=self.manifest.copy();d.loc[d.index[0],'sentence_score']=np.inf
        with self.assertRaises(ValueError):validate_manifest(d,['text_audio'],'perovskite','training')

    def test_partial_is_explicit(self):
        with self.assertRaises(ValueError):validate_manifest(self.manifest.iloc[:1],['audio'],'perovskite','training')
        self.assertEqual(len(validate_manifest(self.manifest.iloc[:1],['audio'],'perovskite','training',True)),1)

    def test_domain_correction_not_silent(self):
        with self.assertRaises(ValueError):validate_manifest(self.manifest,['audio'],'new','training')
        validate_manifest(self.manifest,['audio'],'new','none')

    def test_silence_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'silent.wav';sf.write(p,np.zeros(16000),16000)
            with self.assertRaises(ValueError):extract_audio(p)

    def test_fold_preprocessing_independent_of_test_data(self):
        tr=self.data[self.data.participant_id.ne(self.data.participant_id.iloc[0])]
        te=self.data[self.data.participant_id.eq(self.data.participant_id.iloc[0])].copy()
        before=fit_preprocessor(tr);te[AUDIO]=te[AUDIO]*1000
        self.assertEqual(before,fit_preprocessor(tr))

    def test_end_to_end_saved_outputs(self):
        output=HERE/'smoke_test_existing_data'
        self.assertTrue((output/'answer_predictions.csv').exists())
        emitted=pd.read_csv(output/'answer_predictions.csv')
        features=pd.read_csv(output/'extracted_features.csv')
        for mode in MODES:
            b=joblib.load(HERE/f'artifacts/{mode}_model.joblib')
            p=predict_frame(b,features)
            z=emitted[emitted['mode'].eq(mode)]
            np.testing.assert_allclose(p,z[['prob_'+str(k) for k in LABELS]],atol=1e-12,rtol=1e-12)
        self.assertEqual(len(emitted),240)

if __name__=='__main__': unittest.main(verbosity=2)
