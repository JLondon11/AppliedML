"""IU chest radiograph impression retrieval, report-disjoint evaluation."""
import tarfile, pathlib, xml.etree.ElementTree as ET, hashlib, json
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=pathlib.Path("evidence"); out.mkdir(exist_ok=True)
with tarfile.open("NLMCXR_reports.tgz") as t:
    records=[]
    for m in t:
        if not m.isfile() or not m.name.endswith(".xml"): continue
        root=ET.fromstring(t.extractfile(m).read())
        impression=" ".join((e.text or "") for e in root.iter("AbstractText") if e.get("Label","").upper()=="IMPRESSION").strip()
        ids=[e.get("id") for e in root.iter("parentImage") if e.get("id")]
        if impression and ids: records.append((m.name,ids[0],impression))
records.sort()
wanted={r[1] for r in records}
images={}
with tarfile.open("NLMCXR_png.tgz") as t:
    for m in t:
        key=pathlib.Path(m.name).stem
        if m.isfile() and key in wanted and m.name.lower().endswith(".png"):
            with Image.open(t.extractfile(m)) as im:
                images[key]=np.asarray(im.convert("L").resize((32,32)),dtype=np.float32)/255
rows=[r for r in records if r[1] in images]
assert len(rows)>500
assert len({r[1] for r in rows})==len(rows)
train,test=train_test_split(np.arange(len(rows)),test_size=.2,random_state=42)
X=np.stack([images[r[1]].ravel() for r in rows])
v=TfidfVectorizer(min_df=3,max_features=512,ngram_range=(1,2))
Y=v.fit_transform([rows[i][2] for i in train]).toarray()
T=v.transform([rows[i][2] for i in test]).toarray()
model=Ridge(alpha=100).fit(X[train],Y)
pred=model.predict(X[test])
scores=cosine_similarity(pred,T)
base=cosine_similarity(np.repeat(Y.mean(0)[None,:],len(test),axis=0),T)
rng=np.random.default_rng(42)
def metrics(s):
    ranks=np.argsort(-s,axis=1,kind="stable")
    rank=np.argmax(ranks==np.arange(len(test))[:,None],axis=1)+1
    return {"recall_at_1":float(np.mean(rank<=1)),"recall_at_10":float(np.mean(rank<=10)),"mrr":float(np.mean(1/rank))}
result={"train":len(train),"test":len(test),"ridge":metrics(scores),"mean":metrics(base),"random":metrics(rng.random(scores.shape)),"zero_text_vectors":int(np.sum(np.linalg.norm(T,axis=1)==0)),"scope":"Report-disjoint retrieval, not free-text generation or patient-disjoint clinical validation."}
(out/"metrics.json").write_text(json.dumps(result,indent=2))
np.savez_compressed(out/"scores.npz",scores=scores,baseline=base,test_ids=np.array([rows[i][0] for i in test]),train_ids=np.array([rows[i][0] for i in train]))
fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].imshow(X[test[0]].reshape(32,32),cmap="gray");ax[0].set_title("Held-out radiograph (32 × 32)");ax[0].axis("off")
names=["ridge","mean","random"]; x=np.arange(3)
for j,k in enumerate(["recall_at_1","recall_at_10","mrr"]): ax[1].bar(x+(j-1)*.24,[result[n][k] for n in names],.24,label=k)
ax[1].set_xticks(x,names);ax[1].set_ylabel("Score");ax[1].legend();fig.tight_layout();fig.savefig(out/"retrieval.png",dpi=250)
print(json.dumps(result))
