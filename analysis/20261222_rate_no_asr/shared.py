import sys,os
from pathlib import Path
os.umask(0o077)
H=Path(__file__).resolve().parent
for v in ['tables','figures','cache']:(H/v).mkdir(exist_ok=True)
sys.path[:0]=[str(H/'vendor'),str(H.parent/'20261221_seven')]
import models as m
import numpy as np,pandas as pd
def save(key,data):
    pd.DataFrame(data).to_csv(H/'tables'/(key+'.csv'),index=False,encoding='utf-8-sig',mode='x')
def get(key):
    return pd.read_csv(H/'tables'/(key+'.csv'))
if __name__=='__main__':
    m.setup(m.get('seven'),'TLR')
    p=np.stack([m.fit((tr,[i]))[1][:,0] for i,tr in enumerate(m.LOPO_TR)],axis=1)
    rows=m.replay(p)
    print(pd.DataFrame(rows))
    save('gate',rows)
