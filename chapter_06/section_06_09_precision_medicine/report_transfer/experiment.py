import pathlib,xml.etree.ElementTree as ET,re,collections,json
import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=pathlib.Path("../../../data")
images={p.stem:p for p in root.joinpath("images").rglob("*.png")}
rows=[]
for p in sorted(root.joinpath("reports").rglob("*.xml")):
    tree=ET.parse(p)
    text=" ".join((x.text or "") for x in tree.findall(".//AbstractText") if x.get("Label","").upper()=="IMPRESSION").strip()
    ids=[x.get("id") for x in tree.findall(".//parentImage")]
    ids=[i for i in ids if i in images]
    if text and ids:
        rows.append((p.stem,ids[0],text))
assert len(rows)>500 and len({r[1] for r in rows})==len(rows)
def tokens(t):return re.findall(r"[a-z0-9]+",t.lower())
def f1(a,b):
    a,b=collections.Counter(tokens(a)),collections.Counter(tokens(b))
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))
X=np.stack([np.asarray(Image.open(images[r[1]]).convert("L").resize((32,32)),dtype=np.float32).ravel()/255 for r in rows])
# Group identical normalized impressions to prevent exact report duplication across partitions.
groups=[" ".join(tokens(r[2])) for r in rows]
train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,groups=groups))
assert not set(groups[i] for i in train)&set(groups[i] for i in test)
pca=PCA(n_components=64,random_state=42).fit(X[train])
near=NearestNeighbors(n_neighbors=1).fit(pca.transform(X[train]))
idx=train[near.kneighbors(pca.transform(X[test]),return_distance=False).ravel()]
rng=np.random.default_rng(42)
common=collections.Counter(groups[i] for i in train).most_common(1)[0][0]
records=[]
for i,j,k in zip(test,idx,rng.choice(train,len(test))):
    ref=rows[i][2]
    records.append(dict(report_id=rows[i][0],reference=ref,nearest=rows[j][2],random=rows[k][2],common=common,scores={m:f1(ref,t) for m,t in [("nearest",rows[j][2]),("random",rows[k][2]),("common",common)]}))
summary={m:float(np.mean([r["scores"][m] for r in records])) for m in ["nearest","random","common"]}
pathlib.Path("metrics.json").write_text(json.dumps(dict(train=len(train),test=len(test),summary=summary,records=records,scope="Extractive report transfer, not free-form generation or clinical validation"),indent=2))
fig,ax=plt.subplots(1,2,figsize=(9,4))
ax[0].imshow(X[test[0]].reshape(32,32),cmap="gray");ax[0].axis("off");ax[0].set_title("Held-out radiograph (model input)")
ax[1].boxplot([[r["scores"][m] for r in records] for m in summary],tick_labels=list(summary));ax[1].set_ylabel("Token F1");ax[1].set_ylim(0,1)
fig.tight_layout();fig.savefig("report_transfer.png",dpi=250)
print(json.dumps(dict(train=len(train),test=len(test),summary=summary)))
