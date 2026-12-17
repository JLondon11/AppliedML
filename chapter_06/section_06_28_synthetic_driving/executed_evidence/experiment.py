import pathlib,json,numpy as np
from PIL import Image
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=pathlib.Path("training")
files=sorted((root/"disp_occ_0").glob("*_10.png"))
assert len(files)==200,len(files)
rng=np.random.default_rng(42)
order=rng.permutation(len(files))
train,test=order[:160],order[160:]
def read(i):
    p=files[i]
    d=np.asarray(Image.open(p),dtype=float)/256
    im=np.asarray(Image.open(root/"image_2"/p.name).convert("RGB"),dtype=float)/255
    assert im.shape[:2]==d.shape
    y,x=np.indices(d.shape)
    X=np.dstack([x/d.shape[1],y/d.shape[0],im])
    return X,d,im
xx=[]; yy=[]
for i in train:
    X,d,_=read(i)
    idx=np.flatnonzero(d.ravel()>0)
    idx=rng.choice(idx,min(3000,len(idx)),replace=False)
    xx.append(X.reshape(-1,5)[idx]); yy.append(d.ravel()[idx])
X=np.concatenate(xx); y=np.concatenate(yy)
model=Ridge(alpha=10).fit(X,y)
rows=[]
for i in test:
    X,d,im=read(i); mask=d>0
    pred=model.predict(X.reshape(-1,5)).reshape(d.shape)
    for name,p in [("mean",np.full(d.shape,y.mean())),("ridge",pred)]:
        e=np.abs(p[mask]-d[mask])
        rows.append(dict(scene=files[i].name,model=name,rmse=float(np.sqrt(np.mean(e**2))),mae=float(e.mean()),d1=float(np.mean((e>3)&(e/d[mask]>.05)))))
    if i==test[0]:
        fig,ax=plt.subplots(1,3,figsize=(13,4))
        ax[0].imshow(im);ax[0].set_title("Held-out KITTI scene")
        vmax=np.percentile(d[mask],99)
        ax[1].imshow(np.ma.masked_where(~mask,d),vmin=0,vmax=vmax,cmap="viridis");ax[1].set_title("Reference disparity")
        h=ax[2].imshow(np.ma.masked_where(~mask,pred),vmin=0,vmax=vmax,cmap="viridis");ax[2].set_title("Conditional ridge disparity")
        for a in ax:a.axis("off")
        fig.colorbar(h,ax=ax[1:],label="Disparity (pixels)",shrink=.65)
        fig.savefig("evidence/driving.png",dpi=250,bbox_inches="tight")
result={n:{k:float(np.mean([r[k] for r in rows if r["model"]==n])) for k in ["rmse","mae","d1"]} for n in ["mean","ridge"]}
result.update(train=[files[i].name for i in train],test=[files[i].name for i in test],rows=rows,scope="Single-image conditional disparity baseline; not stereo matching or synthetic training augmentation")
pathlib.Path("evidence/metrics.json").write_text(json.dumps(result,indent=2))
print(json.dumps({n:result[n] for n in ["mean","ridge"]}))
