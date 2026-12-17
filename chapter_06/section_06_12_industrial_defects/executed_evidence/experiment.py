import pathlib,json,csv,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=pathlib.Path("data")
split=next(root.rglob("1cls.csv"))
rows=list(csv.DictReader(split.open()))
base=split.parent.parent
def path(s):
    p=base/s
    if not p.exists(): p=root/s
    assert p.exists(),p
    return p
def read(r):
    return np.asarray(Image.open(path(r["image"])).convert("RGB").resize((64,64)),dtype=np.float32)/255
results=[]; records=[]
fig,axes=plt.subplots(3,4,figsize=(12,9))
for idx,category in enumerate(["candle","capsules","pcb1"]):
    tr=[r for r in rows if r["object"]==category and r["split"]=="train"]
    te=[r for r in rows if r["object"]==category and r["split"]=="test"]
    assert len(tr)>30 and len(te)>20 and all(r["label"]=="normal" for r in tr)
    assert not ({r["image"] for r in tr}&{r["image"] for r in te})
    X=np.stack([read(r).ravel() for r in tr])
    model=PCA(n_components=16,svd_solver="randomized",random_state=42).fit(X)
    Y=np.stack([read(r).ravel() for r in te])
    residuals=np.abs(Y-model.inverse_transform(model.transform(Y))).reshape(-1,64,64,3).mean(-1)
    smooth=np.stack([np.abs(im-gaussian_filter(im,(2,2,0))).mean(-1) for im in Y.reshape(-1,64,64,3)])
    labels=np.array([r["label"]!="normal" for r in te],int)
    assert len(set(labels))==2
    for name,maps in [("pca",residuals),("local_contrast",smooth)]:
        scores=np.quantile(maps.reshape(len(te),-1),.99,axis=1)
        results.append(dict(category=category,model=name,train=len(tr),test=len(te),positive=int(labels.sum()),auroc=roc_auc_score(labels,scores),ap=average_precision_score(labels,scores)))
        records.extend(dict(category=category,model=name,image=r["image"],label=int(l),score=float(s)) for r,l,s in zip(te,labels,scores))
    j=int(np.flatnonzero(labels)[0])
    original=Image.open(path(te[j]["image"])).convert("RGB")
    mask=Image.open(path(te[j]["mask"])).convert("L")
    for ax,im,title in zip(axes[idx],[original,mask,residuals[j],smooth[j]],[category,"Reference mask","PCA residual","Local contrast"]):
        ax.imshow(im,cmap="magma" if title in ["PCA residual","Local contrast"] else "gray")
        ax.set_title(title);ax.axis("off")
fig.tight_layout();fig.savefig("evidence/defects.png",dpi=250)
pathlib.Path("evidence/metrics.json").write_text(json.dumps(dict(results=results,records=records,scope="Authentic defect detection using normal-only reconstruction; not synthetic augmentation efficacy"),indent=2))
print(json.dumps(results))
