import json,pathlib,numpy as np
from sklearn.linear_model import Ridge
from dataset import load
from evaluation import metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng=np.random.default_rng(42)
scenes=list(load("../../../data"))
order=rng.permutation(len(scenes)); train=order[:160]; test=order[160:]
assert not set(train)&set(test)
X=[];Y=[]
for i in train:
    _,x,y=scenes[i]; j=rng.choice(len(y),min(2000,len(y)),replace=False);X.append(x[j]);Y.append(y[j])
X=np.concatenate(X);Y=np.concatenate(Y)
aug=X.copy()
aug[:,2:]=np.clip(aug[:,2:]*rng.uniform(.7,1.3,(len(X),1))+rng.uniform(-.1,.1,(len(X),1)),0,1)
models={"real":Ridge(alpha=10).fit(X,Y),"repeat":Ridge(alpha=20).fit(np.concatenate([X,X]),np.tile(Y,2)),"augmented":Ridge(alpha=20).fit(np.concatenate([X,aug]),np.tile(Y,2))}
rows=[]
for i in test:
    name,x,y=scenes[i]
    for m,model in models.items():rows.append(dict(scene=name,model=m,**metrics(y,model.predict(x))))
summary={m:{q:float(np.mean([r[q] for r in rows if r["model"]==m])) for q in ["rmse","mae","d1"]} for m in models}
pathlib.Path("metrics.json").write_text(json.dumps(dict(train=[scenes[i][0] for i in train],test=[scenes[i][0] for i in test],rows=rows,summary=summary),indent=2))
fig,ax=plt.subplots(figsize=(6,4))
for m in ["repeat","augmented"]:
    base={r["scene"]:r["rmse"] for r in rows if r["model"]=="real"}
    delta=[r["rmse"]-base[r["scene"]] for r in rows if r["model"]==m]
    ax.plot(sorted(delta),label=m)
ax.axhline(0,color="black",linewidth=.8);ax.set_xlabel("Ranked held-out scene");ax.set_ylabel("RMSE change (pixels)");ax.legend();fig.tight_layout();fig.savefig("augmentation.png",dpi=250)
print(json.dumps(summary))
