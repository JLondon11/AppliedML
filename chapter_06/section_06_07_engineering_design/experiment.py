from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'Concrete_Data.csv').to_numpy(float)
assert d.shape==(1030,9) and np.isfinite(d).all()
X,y=d[:,:8],d[:,8]; groups=np.unique(X[:,:7],axis=0,return_inverse=True)[1]
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
assert not set(groups[a])&set(groups[b])
models={'Mean':None,'KNN':make_pipeline(StandardScaler(),KNeighborsRegressor(8)),'Extra trees':ExtraTreesRegressor(n_estimators=200,random_state=42,n_jobs=2)}
rows=[]; preds={}
for name,m in models.items():
    pred=np.full(len(b),y[a].mean()) if m is None else m.fit(X[a],y[a]).predict(X[b]); preds[name]=pred
    rows.append(dict(model=name,rmse=np.sqrt(mean_squared_error(y[b],pred))))
pd.DataFrame(rows).to_csv(p/'prediction_metrics.csv',index=False)
rng=np.random.default_rng(42); out=[]; samples=[]
for target in [25,40,55]:
    pool=a[abs(y[a]-target)<=5]; i,j=rng.choice(pool,(2,200)); w=rng.random((200,1)); gen=w*X[i]+(1-w)*X[j]; gen[:,7]=X[i,7]; base=X[rng.choice(a,200)]
    for name,z in [('Conditional',gen),('Unconditional',base)]:
        pred=models['Extra trees'].predict(z); valid=((z>=X[a].min(0))&(z<=X[a].max(0))).all(1)&(z[:,0]>0)&(z[:,3]>0)
        out.append(dict(target=target,method=name,mae=np.mean(abs(pred-target)),range_valid=valid.mean(),n=len(z)))
        samples.extend(np.column_stack([np.full(len(z),target),np.full(len(z),name=='Conditional'),z,pred,valid]))
pd.DataFrame(out).to_csv(p/'generation_metrics.csv',index=False); np.savez_compressed(p/'evidence.npz',train=a,test=b,observed=y[b],predicted=preds['Extra trees'],samples=np.array(samples))
fig,ax=plt.subplots(1,2,figsize=(8,3.5),layout='constrained'); ax[0].scatter(y[b],preds['Extra trees'],s=13,alpha=.65,color='#286D80'); ax[0].plot([0,85],[0,85],ls='--',color='#777777'); ax[0].set(xlabel='Measured strength (MPa)',ylabel='Predicted strength (MPa)',title='(a) Held-out mixtures');
for method,c in [('Conditional','#286D80'),('Unconditional','#B66A3C')]:
    q=[r for r in out if r['method']==method]; ax[1].plot([r['target'] for r in q],[r['mae'] for r in q],marker='o',label=method,color=c)
ax[1].set(xlabel='Target strength (MPa)',ylabel='Predicted target MAE (MPa)',title='(b) Candidate screening',xticks=[25,40,55]);ax[1].legend(frameon=False);fig.savefig(p/'evaluation.png',dpi=300);print(len(a),len(b),len(np.unique(groups)),rows,out)
