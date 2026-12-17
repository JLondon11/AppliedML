from pathlib import Path
import cv2,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage import data
import csv, hashlib, json, skimage
out=Path(__file__).parent
l,r,g=data.stereo_motorcycle(); ref=np.isfinite(g)&(g>0)&(g<96)
a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (l,r)]
bm=cv2.StereoBM_create(96,15);bm.setTextureThreshold(10);bm.setUniquenessRatio(15)
sg=cv2.StereoSGBM_create(minDisparity=0,numDisparities=96,blockSize=7,P1=392,P2=1568,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=80,speckleRange=2,preFilterCap=31,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
rows=[]; preds=[]
for name,m in [('StereoBM',bm),('StereoSGBM',sg)]:
 d=m.compute(a,b).astype(np.float32)/16; v=ref&(d>0)&(d<96); e=np.abs(d-g); preds.append((d,v,e)); rows.append(dict(method=name,reference=int(ref.sum()),valid=int(v.sum()),coverage=float(v.sum()/ref.sum()),mae=float(e[v].mean()),rmse=float(np.sqrt((e[v]**2).mean())),bad3=float(((e[v]>3).sum()+(ref&~v).sum())/ref.sum())))
with open(out/'metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
np.savez_compressed(out/'predictions.npz',reference=g,reference_valid=ref,bm=preds[0][0],sgbm=preds[1][0])
(out/'provenance.json').write_text(json.dumps(dict(opencv=cv2.__version__,skimage=skimage.__version__,numpy=np.__version__,hashes={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in [('left',l),('right',r),('reference',g)]}),indent=2))
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(3,2,figsize=(6.5,7.5),layout=None); ax=ax.ravel()
for p,img,title in [(0,l,'A  Left photograph'),(1,r,'B  Right photograph')]:ax[p].imshow(img);ax[p].set_title(title,loc='left')
for p,img,mask,title in [(2,g,ref,'C  Reference disparity'),(3,preds[0][0],preds[0][1],'D  StereoBM disparity'),(4,preds[1][0],preds[1][1],'E  StereoSGBM disparity')]:
 im=ax[p].imshow(np.ma.masked_where(~mask,img),vmin=0,vmax=96,cmap='viridis');ax[p].set_title(title,loc='left')
ax[5].imshow(np.where(ref, np.where(preds[1][1],np.minimum(preds[1][2],12),np.nan),np.nan),vmin=0,vmax=12,cmap='magma');ax[5].set_title('F  StereoSGBM absolute error',loc='left');fig.colorbar(ax[5].images[0],cax=fig.add_axes([.57,.085,.35,.018]),orientation='horizontal',label='Error (px)',extend='max')
fig.colorbar(im,cax=fig.add_axes([.08,.085,.35,.018]),orientation='horizontal',label='Disparity (px)')
fig.subplots_adjust(left=.04,right=.96,top=.91,bottom=.16,hspace=.25,wspace=.08)
fig.text(.5,.018,'White: invalid reference or missing estimate; error scale capped at 12 px.',ha='center',fontsize=8)
for x in ax:x.set_axis_off();x.set_facecolor('#e8e8e8')
fig.suptitle('Middlebury motorcycle | single-scene stereo evaluation',fontsize=11)
for ext in ['png','pdf']:fig.savefig(out/f'stereo_plate.{ext}',dpi=300)
print(rows)
