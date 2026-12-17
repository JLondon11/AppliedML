from pathlib import Path
import numpy as np
from PIL import Image
def load(root):
    files=sorted(Path(root).rglob("disp_occ_0/*_10.png"))
    assert len(files)==200
    for p in files:
        d=np.asarray(Image.open(p),dtype=float)/256
        rgb=np.asarray(Image.open(p.parent.parent/"image_2"/p.name).convert("RGB"),dtype=float)/255
        assert rgb.shape[:2]==d.shape
        y,x=np.indices(d.shape)
        mask=d>0
        yield p.stem,np.column_stack((x[mask]/d.shape[1],y[mask]/d.shape[0],rgb[mask])),d[mask]
