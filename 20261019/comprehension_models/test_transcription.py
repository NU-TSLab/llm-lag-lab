import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import whisper
import transcribe_answers as app

class TranscriptionTests(unittest.TestCase):
    def test_resume_hash_and_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            j=Path(folder)/'a.json';t=Path(folder)/'a.txt';cfg={'model':'test'}
            self.assertEqual(app.resume_state(j,t,'hash',cfg),'pending')
            app.atomic_text(j,json.dumps({'audio_sha256':'hash','configuration':cfg}))
            self.assertEqual(app.resume_state(j,t,'hash',cfg),'conflict')
            app.atomic_text(t,'text')
            self.assertEqual(app.resume_state(j,t,'hash',cfg),'done')
            self.assertEqual(app.resume_state(j,t,'changed',cfg),'conflict')
            self.assertEqual(app.resume_state(j,t,'hash',{'model':'other'}),'conflict')

    def test_mock_pipeline_and_manual_edit_preservation(self):
        # 実音声の認識精度検証ではなく、保存と再開の制御フロー検証。
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=root/'answers';src.mkdir();out=root/'output';cp=root/'fake.pt'
            cp.write_bytes(b'test checkpoint - never loaded')
            wave=src/'person_q1.wav';sf.write(wave,.1*np.sin(np.arange(16000)*.1),16000)
            original=app.sha256(wave)
            class FakeModel:
                def transcribe(self,*a,**kw):
                    self.assertions=kw
                    return {'text':'テストの回答です。','segments':[], 'language':'ja'}
            argv=['transcribe_answers.py','--input-dir',str(src),'--output-dir',str(out),
                  '--model',str(cp),'--device','cpu','--threads','1']
            with patch.object(sys,'argv',argv),patch.object(whisper,'load_model',return_value=FakeModel()) as load,contextlib.redirect_stdout(io.StringIO()):
                app.main();self.assertEqual(load.call_count,1)
                txt=out/'text/person_q1.txt';self.assertEqual(txt.read_text().strip(),'テストの回答です。')
                app.atomic_text(txt,'人間が修正した文\n')
                app.main();self.assertEqual(load.call_count,1)
                self.assertIn('人間が修正した文',(out/'transcriptions.csv').read_text(encoding='utf-8-sig'))
                self.assertEqual(json.loads((out/'json/person_q1.json').read_text())['text'],'テストの回答です。')
            self.assertEqual(original,app.sha256(wave))

if __name__=='__main__':unittest.main(verbosity=2)
