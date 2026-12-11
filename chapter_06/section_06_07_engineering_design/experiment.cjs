function experiment(data){
let seed=42;function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
const groups=[...new Set(data.map(x=>x.slice(0,7).join(",")))];for(let i=groups.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[groups[i],groups[j]]=[groups[j],groups[i]]}
const test=new Set(groups.slice(0,Math.ceil(groups.length*.2)));const tr=data.filter(x=>!test.has(x.slice(0,7).join(","))),te=data.filter(x=>test.has(x.slice(0,7).join(",")));
const mean=tr.reduce((s,x)=>s+x[8],0)/tr.length;
const scale=Array.from({length:8},(_,j)=>Math.sqrt(tr.reduce((s,x)=>s+x[j]**2,0)/tr.length)||1);
function predict(x){const near=tr.map(y=>[y[8],x.slice(0,8).reduce((s,v,j)=>s+((v-y[j])/scale[j])**2,0)]).sort((a,b)=>a[1]-b[1]).slice(0,8);return near.reduce((s,v)=>s+v[0],0)/8}
const rmse=Math.sqrt(te.reduce((s,x)=>s+(predict(x)-x[8])**2,0)/te.length);
const results=[];for(const target of [25,40,55]){let errors=[],baseline=[];for(let i=0;i<200;i++){const pool=tr.filter(x=>Math.abs(x[8]-target)<=5);const a=pool[Math.floor(rand()*pool.length)],b=pool[Math.floor(rand()*pool.length)],w=rand();const x=a.slice(0,8).map((v,j)=>j===7?a[7]:w*v+(1-w)*b[j]);errors.push(Math.abs(predict(x)-target));baseline.push(Math.abs(predict(tr[Math.floor(rand()*tr.length)])-target));}results.push({target,conditionalMAE:errors.reduce((a,b)=>a+b)/200,unconditionalMAE:baseline.reduce((a,b)=>a+b)/200})}
return {train:tr.length,test:te.length,baselineRMSE:Math.sqrt(te.reduce((s,x)=>s+(x[8]-mean)**2,0)/te.length),knnRMSE:rmse,results}}

const fs=require('node:fs'); const data=fs.readFileSync(__dirname+'/data/concrete.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(',').map(Number)); console.log(JSON.stringify(experiment(data),null,2));
