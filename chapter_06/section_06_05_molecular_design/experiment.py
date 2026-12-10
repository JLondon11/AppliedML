from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, Draw
import matplotlib.pyplot as plt
import csv
RDLogger.DisableLog('rdApp.*')
root=Path(__file__).resolve().parent
source=Path(RDConfig.RDDataDir)/'NCI/first_5K.smi'
mols=set()
for line in source.read_text().splitlines():
 m=Chem.MolFromSmiles(line.split()[0]);
 if m is not None: mols.add(Chem.MolToSmiles(m))
s=np.array(sorted(mols)); rng=np.random.default_rng(618); rng.shuffle(s); train=s[:int(.8*len(s))]; test=s[len(train):]; tr=set(train); te=set(test)
rows=[]; generated={}
for order in [1,2,3]:
 counts=defaultdict(Counter)
 for seq in train:
  t='^'*order+seq+'$'
  for i in range(order,len(t)): counts[t[i-order:i]][t[i]]+=1
 valid=[]
 for j in range(2000):
  t='^'*order
  for k in range(160):
   c=counts.get(t[-order:]);
   if not c: break
   a=list(c); p=np.array(list(c.values()),float); z=rng.choice(a,p=p/p.sum());
   if z=='$':
    m=Chem.MolFromSmiles(t[order:]);
    if m is not None and m.GetNumAtoms()>0: valid.append(Chem.MolToSmiles(m))
    break
   t+=z
 u=set(valid); novel=u-tr; generated[order]=sorted(novel); rows.append([order,2000,len(valid),len(u),len(novel),len(novel&te)])
with open(root/'metrics.csv','w') as f:
 w=csv.writer(f);w.writerow(['context_length','attempts','valid','unique_valid','unique_not_in_train','heldout_exact_matches']);w.writerows(rows)
with open(root/'generated.csv','w') as f:
 w=csv.writer(f);w.writerow(['context_length','canonical_smiles']);w.writerows((k,s) for k,v in generated.items() for s in v)
np.savez_compressed(root/'split.npz',train=train,test=test)
fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained'); a=np.array(rows); ax[0].plot(a[:,0],a[:,2]/20,'o-',label='Valid');ax[0].plot(a[:,0],a[:,4]/20,'s-',label='Unique, absent from training');ax[0].set(xlabel='Character context length',ylabel='Percent of attempts',xticks=[1,2,3],ylim=(0,100));ax[0].legend(frameon=False);ax[0].grid(alpha=.2)
for label,seq in [('Held-out NCI',test),('Generated, context 3',generated[3])]:
 vals=[Descriptors.MolWt(Chem.MolFromSmiles(t)) for t in seq];ax[1].hist(vals,bins=np.arange(0,1250,50),density=True,histtype='step',lw=2,label=label)
ax[1].set(xlabel='Molecular weight (Da)',ylabel='Density');ax[1].legend(frameon=False);fig.savefig(root/'molecular_evaluation.pdf');print(len(train),len(test),rows)
