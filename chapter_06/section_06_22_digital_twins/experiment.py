import numpy as np
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression
from scipy.stats import norm
p=Path(__file__).resolve().parent; d=sm.datasets.stackloss.load_pandas().data.to_numpy(); y=d[:,0]; x=d[:,1:]; n=15; m=LinearRegression().fit(x[:n],y[:n]); pred=m.predict(x[n:]); sd=np.sqrt(np.sum((y[:n]-m.predict(x[:n]))**2)/(n-4)); base=np.repeat(y[:n].mean(),len(pred)); bs=y[:n].std(ddof=1); rng=np.random.default_rng(19); samples=pred[:,None]+sd*rng.standard_normal((len(pred),1000)); rows=[]
for a,s in [(base,bs),(pred,sd)]:
 rows.append([np.sqrt(np.mean((y[n:]-a)**2)),np.mean(abs(y[n:]-a)),np.mean(abs(y[n:]-a)<=1.645*s),-np.mean(norm.logpdf(y[n:],a,s))])
np.savetxt(p/'metrics.csv',rows,delimiter=',',header='RMSE,MAE,coverage90,NLL',comments='');np.savez_compressed(p/'evidence.npz',data=d,train_count=n,mean=pred,baseline=base,samples=samples,sigma=sd)
fig,ax=plt.subplots(1,2,figsize=(8,3.4),layout='constrained');t=np.arange(n+1,len(y)+1);ax[0].errorbar(t,pred,yerr=1.645*sd,fmt='o',color='#397D91',label='Conditional 90% interval');ax[0].scatter(t,y[n:],marker='D',color='#a65c35',label='Measured');ax[0].plot(t,base,'--',color='#929ba2',label='Training mean');ax[0].set(xlabel='Held-out operating day',ylabel='Stack loss');ax[0].legend(fontsize=7,frameon=False);ax[1].scatter(y[n:],base,label='Training mean',color='#929ba2');ax[1].scatter(y[n:],pred,label='Conditional mean',color='#397D91');lo=min(y[n:].min(),pred.min())-1;hi=max(y[n:].max(),pred.max(),base.max())+1;ax[1].plot([lo,hi],[lo,hi],'k--',lw=.7);ax[1].set(xlabel='Measured stack loss',ylabel='Predicted stack loss',xlim=(lo,hi),ylim=(lo,hi));ax[1].legend(fontsize=8,frameon=False);fig.savefig(p/'evaluation.pdf');print(rows,sd)
