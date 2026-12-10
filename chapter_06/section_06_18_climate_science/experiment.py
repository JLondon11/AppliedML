import numpy as np
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression
from scipy.stats import norm
p=Path(__file__).resolve().parent
x=sm.datasets.elnino.load_pandas().data.iloc[:,1:].to_numpy().ravel(); t=np.arange(len(x)); n=50*12
cl=x[:n].reshape(-1,12).mean(0); a=x-cl[t%12]; model=LinearRegression().fit(a[:n-1,None],a[1:n]); sd=np.std(a[1:n]-model.predict(a[:n-1,None]),ddof=2); idx=t[n:]; pred=cl[idx%12]+model.predict(a[idx-1,None]); base=cl[idx%12]; bs=np.std(a[:n],ddof=1); rng=np.random.default_rng(19); samples=pred[:,None]+sd*rng.standard_normal((len(idx),1000)); rows=[]
for name,m,s in [('Climatology',base,bs),('Conditional Gaussian AR1',pred,sd)]:
 y=x[idx]; rows.append([np.sqrt(np.mean((y-m)**2)),np.mean(abs(y-m)),np.mean(abs(y-m)<=norm.ppf(.95)*s),-np.mean(norm.logpdf(y,m,s))])
np.savetxt(p/'metrics.csv',rows,delimiter=',',header='RMSE_C,MAE_C,coverage90,NLL',comments=''); np.savez_compressed(p/'evidence.npz',observed=x,test_indices=idx,mean=pred,baseline=base,samples=samples,sigma=sd)
fig,ax=plt.subplots(2,1,figsize=(8,4.8),layout='constrained'); yr=1950+idx/12; ax[0].fill_between(yr,pred-1.645*sd,pred+1.645*sd,color='#8bbbc5',alpha=.45,label='90% predictive interval');ax[0].plot(yr,x[idx],color='#24394b',lw=1,label='Observed');ax[0].plot(yr,pred,color='#a65c35',lw=.9,label='Conditional mean');ax[0].set(ylabel='SST (°C)');ax[0].legend(ncol=3,fontsize=8,frameon=False);ax[1].plot(yr,x[idx]-base,label='Climatology',color='#929ba2');ax[1].plot(yr,x[idx]-pred,label='Conditional Gaussian',color='#397D91');ax[1].axhline(0,color='black',lw=.5);ax[1].set(xlabel='Year',ylabel='Forecast error (°C)');ax[1].legend(frameon=False,fontsize=8);fig.savefig(p/'evaluation.pdf');print(rows,model.coef_,sd)
