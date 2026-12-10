from pathlib import Path
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Hypothesis generation: stochastic feature subset proposals, evaluated on untouched patients.
p=Path(__file__).resolve().parent
X,y=load_diabetes(return_X_y=True,scaled=False)
tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=61)
a,b=train_test_split(tr,test_size=.25,random_state=62)
from sklearn.preprocessing import StandardScaler
sc=StandardScaler().fit(X[a]); Z=sc.transform(X)
rng=np.random.default_rng(63); masks=np.array([rng.choice(10,3,replace=False) for _ in range(120)])
loss=np.array([mean_squared_error(y[b],Ridge(alpha=10).fit(Z[a][:,m],y[a]).predict(Z[b][:,m])) for m in masks]); best=masks[loss.argmin()]
sc=StandardScaler().fit(X[tr]); Z=sc.transform(X)
models=[np.arange(10),masks[0],best]; preds=np.array([Ridge(alpha=10).fit(Z[tr][:,m],y[tr]).predict(Z[te][:,m]) for m in models]); rmse=np.sqrt(np.mean((preds-y[te])**2,axis=1)); print(len(tr),len(te),best,rmse)
np.savetxt(p/'metrics.csv',rmse,header='test_RMSE: all_features,first_proposal,selected_proposal',delimiter=',');np.savez_compressed(p/'evidence.npz',train=tr,test=te,proposal_train=a,validation=b,masks=masks,validation_mse=loss,predictions=preds,observed=y[te]);
fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained');ax[0].scatter(np.arange(len(loss)),np.sqrt(loss),s=12,color='#397D91');ax[0].scatter(loss.argmin(),np.sqrt(loss.min()),color='#a65c35',label='Selected');ax[0].set(xlabel='Proposal index',ylabel='Validation RMSE',title='(a) Candidate screening');ax[0].legend(frameon=False);ax[1].scatter(y[te],preds[2],s=15,color='#397D91',alpha=.7);ax[1].plot([0,350],[0,350],'k--',lw=.7);ax[1].set(xlabel='Observed progression',ylabel='Predicted progression',title='(b) Held-out evaluation');fig.savefig(p/'evaluation.pdf')
