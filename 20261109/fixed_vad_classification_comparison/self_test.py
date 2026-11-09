"""Small deterministic definition tests, no source changes."""
import numpy as np
import run_comparison as m

def main():
    x=np.zeros(100,bool);x[10:35]=True;x[45:70]=True
    native=m.features(x);group=m.join(x);separate=m.features(x,group);merged=m.features(group)
    assert np.allclose(native,[.1,.25,5/6])
    assert np.allclose(separate,[.1,.6,5/6])
    assert np.allclose(merged,[.1,.6,1.])
    assert np.isnan(m.features(np.zeros(100,bool))).all()
    # >=200ms gaps must not be joined; leading/trailing silence remains in place.
    y=np.zeros(100,bool);y[10:30]=True;y[50:70]=True
    assert np.array_equal(m.join(y),y)
    assert not group[:10].any() and not group[70:].any()
    print('PASS: original vs separated definitions; no-activity NaN; 200ms boundary; timeline preserved.')
if __name__=='__main__':main()
