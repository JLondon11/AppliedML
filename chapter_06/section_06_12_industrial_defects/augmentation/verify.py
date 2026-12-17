import json, pathlib, collections, math
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
d=json.loads(pathlib.Path("metrics.json").read_text())
groups=collections.defaultdict(list)
for r in d["records"]:
    assert math.isfinite(r["score"]) and r["label"] in (0,1)
    groups[r["category"],r["seed"],r["model"]].append(r)
assert len(groups)==45
values={}
for r in d["results"]:
    key=r["category"],r["seed"],r["model"]
    assert key not in values
    rows=groups[key]
    assert len({x["image"] for x in rows})==len(rows)
    y=[x["label"] for x in rows]; s=[x["score"] for x in rows]
    v=[roc_auc_score(y,s),average_precision_score(y,s)]
    np.testing.assert_allclose(v,[r["auroc"],r["ap"]],rtol=0,atol=1e-12)
    values[key]=v
assert set(values)==set(groups)
comparisons=[]
for cat in sorted(d["summary"]):
    for seed in [42,43,44,45,46]:
        keys=[(cat,seed,m) for m in ["real_only","oversampled","synthetic_augmented"]]
        ids=[{r["image"]:r["label"] for r in groups[k]} for k in keys]
        assert ids[0]==ids[1]==ids[2]
        comparisons.append(dict(category=cat,seed=seed,delta_auroc=float(values[keys[2]][0]-values[keys[0]][0]),delta_ap=float(values[keys[2]][1]-values[keys[0]][1])))
    for model in d["summary"][cat]:
        v=np.mean([values[cat,s,model] for s in [42,43,44,45,46]],axis=0)
        np.testing.assert_allclose(v,[d["summary"][cat][model]["auroc"],d["summary"][cat][model]["ap"]],rtol=0,atol=1e-12)
report=dict(records=len(d["records"]),evaluations=len(values),metrics_verified=90,summary_metrics_verified=18,paired_comparisons=comparisons)
pathlib.Path("verification.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report))
