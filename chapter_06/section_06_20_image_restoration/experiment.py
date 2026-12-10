import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.ndimage import gaussian_filter
from numpy.lib.stride_tricks import sliding_window_view
import csv
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
Path('Figures').mkdir(exist_ok=True)
# Empirical Gaussian patch prior, trained on disjoint spatial region of real microscopy image.
x=img_as_float(data.cell()); h,w=x.shape; cut=w//2
train=x[:,:cut]; test=x[:,cut+4:]; rng=np.random.default_rng(61); sigma=.08
p=7; patches=sliding_window_view(train,(p,p)).reshape(-1,p*p)[::4]; mu=patches.mean(0); cov=np.cov(patches,rowvar=False); gain=np.linalg.solve(cov+sigma**2*np.eye(p*p),cov)
y=test+rng.normal(0,sigma,test.shape); yp=sliding_window_view(np.pad(y,p//2,mode='reflect'),(p,p)).reshape(-1,p*p); post=(mu+(yp-mu)@gain)[:,p*p//2].reshape(test.shape); base=gaussian_filter(y,1)
rows=[]
for name,a in [('Noisy',y),('Gaussian smoothing',base),('Gaussian patch posterior',post)]:
 rows.append([name,peak_signal_noise_ratio(test,a,data_range=1),structural_similarity(test,a,data_range=1),np.sqrt(np.mean((test-a)**2)),np.mean(a-test)])
with open('pass16_restoration.csv','w') as f:
 z=csv.writer(f);z.writerow(['method','PSNR_dB','SSIM','RMSE','mean_bias']);z.writerows(rows)
np.savez_compressed('pass16_restoration.npz',source=x,reference=test,noisy=y,baseline=base,posterior=post,mean=mu,covariance=cov,split_column=cut,sigma=sigma)
fig,ax=plt.subplots(2,3,figsize=(9,7),layout='constrained'); crop=np.s_[150:430,20:250]; vmax=.22
for a,im,t in zip(ax.flat,[test,y,post,np.abs(y-test),np.abs(base-test),np.abs(post-test)],['(a) Reference','(b) Corrupted observation','(c) Posterior mean','(d) Input error','(e) Smoothing error','(f) Posterior error']):
 err=t[1] in 'def'; m=a.imshow(im[crop],cmap='magma' if err else 'gray',vmin=0,vmax=vmax if err else 1);a.set_title(t,fontsize=10,loc='left');a.set_axis_off()
fig.colorbar(m,ax=ax[1,:],shrink=.8,label='Absolute intensity error');fig.savefig('Figures/pass16_restoration.pdf');plt.close(fig)
print(rows)
