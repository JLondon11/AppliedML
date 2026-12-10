import numpy as np, csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.covariance import LedoitWolf
from pathlib import Path
R=Path(__file__).parent; rows=[]; evidence={}
(R/'Figures').mkdir(exist_ok=True)
for name,ds in [('Breast cancer',load_breast_cancer()),('Wine chemistry',load_wine())]:
 X,y=ds.data,ds.target; evidence[name+'_X']=X; evidence[name+'_y']=y
 for seed in range(20):
  tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed); rng=np.random.default_rng(seed); small=np.concatenate([rng.choice(tr[y[tr]==c],12,replace=False) for c in np.unique(y)]); assert not set(small)&set(te)
  sc=StandardScaler().fit(X[small]); a=sc.transform(X[small]); b=sc.transform(X[te]); labels=y[small]; g=[]; boot=[]; gy=[]
  for c in np.unique(y):
   v=a[labels==c]; cov=LedoitWolf().fit(v); g.append(rng.multivariate_normal(cov.location_,cov.covariance_,48)); boot.append(v[rng.integers(len(v),size=48)]); gy.extend([c]*48)
  for method,extra in [('Real only',None),('Bootstrap',boot),('Gaussian',g)]:
   xx=a if extra is None else np.vstack([a,*extra]); yy=labels if extra is None else np.r_[labels,gy]; pred=LogisticRegression(max_iter=2000).fit(xx,yy).predict(b); rows.append((name,seed,method,balanced_accuracy_score(y[te],pred))); evidence[f'{name}_{seed}_{method}_pred']=pred
  evidence[f'{name}_{seed}_train']=small; evidence[f'{name}_{seed}_test']=te; evidence[f'{name}_{seed}_generated']=np.vstack(g)
with open(R/'pass17_metrics.csv','w') as f:
 w=csv.writer(f);w.writerow(['dataset','seed','method','balanced_accuracy']);w.writerows(rows)
np.savez_compressed(R/'pass17_evidence.npz',**evidence)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False});fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
for ax,name in zip(axs,['Breast cancer','Wine chemistry']):
 v=np.array([[r[3] for r in rows if r[0]==name and r[2]==m] for m in ['Real only','Bootstrap','Gaussian']]); print(name,v.mean(1), (v[2]-v[0]).mean(),(v[2]>v[0]).sum()); ax.plot(np.arange(3),v,color='#aab8c1',alpha=.45,lw=.8);ax.scatter(np.repeat(np.arange(3),20),v.ravel(),s=12,color='#397D91',alpha=.55);ax.plot(range(3),v.mean(1),'o-',color='#a65c35',lw=2,label='Mean');ax.set(xticks=range(3),xticklabels=['Real only','Bootstrap','Gaussian'],ylabel='Balanced accuracy',title=name,ylim=(.86,1.02));ax.grid(axis='y',alpha=.2)
axs[1].legend(frameon=False,loc='lower right');fig.savefig(R/'Figures/pass17_augmentation.pdf')
