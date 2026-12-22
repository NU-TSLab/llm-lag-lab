from pathlib import Path
import sys,os
os.umask(0o077)
H=Path(__file__).resolve().parent
for sub in ('cache','tables','figures'):
    (H/sub).mkdir(exist_ok=True)
sys.path.insert(0,str(H.parent/'20261221_seven'))
import models as m
import numpy as np
import pandas as pd

names=dict(T='発声待ち時間',L='平均連続発話時間',R='内部発話割合',P='平均ポーズ長',S='平均話速',W='話速のばらつき',G='録音全体の発話割合',D='ポーズ合計時間',H='0.5秒以上のポーズ数／分')
K=''.join(names)
def save(name,df):
    pd.DataFrame(df).to_csv(H/'tables'/(name+'.csv'),encoding='utf-8-sig',mode='x',index=False)

if __name__=='__main__':
    m.H=H
    m.save=save
    d=m.get('seven').query("condition=='main'").copy()
    assert len(d)==224 and set(d.id)==set(m.IDS) and (d.runs>=1).all()
    assert np.bincount(m.Y).tolist()==[12,9,11]
    d['G']=d.whole_ratio
    d['D']=(d.speech_span_seconds-d.active_seconds).round(2)
    d['H']=d.long_pauses_per_min
    np.testing.assert_allclose(d.D,d.P*(d.runs-1),atol=1e-10)
    np.testing.assert_allclose(d.G,np.minimum(1,d.active_seconds/d.duration),atol=1e-10)
    assert all(set(tr)==set(range(32))-{i} for i,tr in enumerate(m.LOPO_TR))
    print('missing',d[list(K)].isna().sum().to_dict(),flush=True)
    m.setup(d,'TLR')
    pa=np.stack([m.fit((tr,[i]))[1][:,0] for i,tr in enumerate(m.LOPO_TR)],axis=1)
    check=pd.DataFrame(m.replay(pa))
    save('gate',check)
    print(check,flush=True)
    save('features',d[['id','q',*K]])
    m.run(d,K,'nine',workers=12,nest=True)
