import numpy as np
def metrics(y,p):
    assert y.shape==p.shape and np.isfinite(p).all() and (y>0).all()
    e=np.abs(y-p)
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(e.mean()),d1=float(np.mean((e>3)&(e/y>.05))))
