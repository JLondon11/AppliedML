import pathlib,csv,json,numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=pathlib.Path("../../../data")
split=next(root.rglob("1cls.csv"))
rows=list(csv.DictReader(split.open()))
def read(r):
    p=split.parent.parent/r["image"]
    if not p.exists():p=root/r["image"]
    return np.asarray(Image.open(p).convert("RGB").resize((64,64)),dtype=np.float32)/255
def features(a):
    g=a.reshape(8,8,8,8,3).transpose(0,2,1,3,4)
    return np.concatenate([g.mean((2,3)).ravel(),g.std((2,3)).ravel()])
results=[]; records=[]
fig,ax=plt.subplots(3,3,figsize=(9,9))
for k,cat in enumerate(["candle","capsules","pcb1"]):
    normal=[r for r in rows if r["object"]==cat and r["split"]=="train"]
    test=[r for r in rows if r["object"]==cat and r["split"]=="test"]
    assert all(r["label"]=="normal" for r in normal)
    assert not set(r["image"] for r in normal)&set(r["image"] for r in test)
    for seed in [42,43,44,45,46]:
        rng=np.random.default_rng(seed)
        neg=[r for r in test if r["label"]=="normal"]
        pos=[r for r in test if r["label"]!="normal"]
        # Reserve 10 real positives for supervised training; evaluate on remaining positives and all test negatives.
        chosen=rng.permutation(len(pos)); real=[pos[i] for i in chosen[:10]]
        held=[pos[i] for i in chosen[10:]]+neg
        normals=[read(normal[i]) for i in rng.choice(len(normal),100,replace=False)]
        realimgs=[read(r) for r in real]
        synthetic=[]
        for a in normals:
            b=a.copy(); y,x=rng.integers(0,53,size=2)
            b[y:y+12,x:x+12]=np.clip(b[y:y+12,x:x+12]+rng.choice([-0.35,0.35]),0,1)
            synthetic.append(b)
        if seed==42:
            for a,img,t in zip(ax[k],[normals[0],synthetic[0],realimgs[0]],[cat+" normal","Synthetic defect","Real defect (training)"]):
                a.imshow(img);a.set_title(t);a.axis("off")
        Xtest=np.stack([features(read(r)) for r in held]); ytest=np.array([r["label"]!="normal" for r in held],int)
        for name,positives in [("real_only",realimgs),("oversampled",realimgs*11),("synthetic_augmented",realimgs+synthetic)]:
            X=np.stack([features(a) for a in normals+positives]); y=np.array([0]*len(normals)+[1]*len(positives))
            scaler=StandardScaler().fit(X)
            model=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=seed).fit(scaler.transform(X),y)
            score=model.decision_function(scaler.transform(Xtest))
            results.append(dict(category=cat,seed=seed,model=name,auroc=roc_auc_score(ytest,score),ap=average_precision_score(ytest,score)))
            records.extend(dict(category=cat,seed=seed,model=name,image=r["image"],label=int(l),score=float(s)) for r,l,s in zip(held,ytest,score))
fig.tight_layout();fig.savefig("augmentation.png",dpi=250)
summary={cat:{m:{q:float(np.mean([r[q] for r in results if r["category"]==cat and r["model"]==m])) for q in ["auroc","ap"]} for m in ["real_only","oversampled","synthetic_augmented"]} for cat in ["candle","capsules","pcb1"]}
pathlib.Path("metrics.json").write_text(json.dumps(dict(summary=summary,results=results,records=records,scope="Repeated custom few-shot split of VisA official test positives; not official benchmark; repeats overlap"),indent=2))
print(json.dumps(summary))
