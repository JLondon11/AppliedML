/** Regenerate a 468pt real-data concrete grouped-error SVG.
 * Source: 229 original measured Yeh heldout outcomes, grouped by 86 mixes.
 * Scientific uncertainty comes from reproducible original-mix resampling,
 * not from 229 independent mix formulation draws.
 */
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const root=__dirname;
const dir=path.join(root,"grouped_holdout_science");
const original=fs.readFileSync(path.join(root,"Concrete_Data_Yeh.csv"));
const heldout=fs.readFileSync(path.join(root,"heldout_test_predictions.csv"));
function blob(b){return crypto.createHash("sha1").update(Buffer.concat([Buffer.from("blob "+b.length+"\x00"),b])).digest("hex")}
if(blob(original)!=="93f829fc160bac648bc84d034574a18b3685a2ef"||
   blob(heldout)!=="3bd101919ec0a55f28afce6bfe1af8131bb99c67")throw Error("Original source bytes changed");
const audited=JSON.parse(fs.readFileSync(path.join(dir,"original_229_grouped_age_uncertainty.json"),"utf8"));
if(audited.heldout_original_observations!==229||audited.independent_test_mix_formulation_groups!==86||
 audited.independently_physically_tested_generated_mix_proposals!==0)throw Error("Original measured evidence changed");
function makeSvg(a) {
 const bands=[["age_le_7","≤ 7 days"],["age_8_to_28","8–28 days"],["age_29_to_90","29–90 days"],["age_gt_90","> 90 days"]];
 const t=(x,y,txt,sz=12,col="#304c5b",w=400,anchor="start")=>`<text x="${x}" y="${y}" font-family="Arial,Helvetica,sans-serif" font-size="${sz}" font-weight="${w}" text-anchor="${anchor}" fill="${col}">${txt}</text>`;
 const l=(x,y,x2,y2,col="#dce5ea",w=1)=>`<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="${w}"/>`;
 let svg=[`<svg xmlns="http://www.w3.org/2000/svg" width="468" height="435" viewBox="0 0 468 435" role="img" aria-label="Measured Yeh concrete heldout strength RMSE by curing age with group-bootstrap uncertainty"><rect width="468" height="435" fill="white"/>`,t(17,30,"Concrete strength: measured held-out errors",17,"#173c51",700),t(17,52,"229 observed tests across 86 distinct mix formulations",11,"#536f7d"),t(17,77,"A   Error varies by curing age",13,"#26526c",700)];
 const x=v=>190+v/12.5*245;
 for(let val=0;val<=12;val+=3){let xx=x(val);svg.push(l(xx,105,xx,267),t(xx,283,String(val),11,"#69808a",400,"middle"));}
 for(let i=0;i<bands.length;i++){const [key,label]=bands[i],r=a.curing_age_error[key],y=127+i*43;svg.push(t(18,y+5,label,12,"#365668",700),t(110,y+5,`n=${r.n}`,11,"#647d88"),l(x(0),y,x(r.rmse_mpa),y,"#7c9ba9",2),`<circle cx="${x(r.rmse_mpa).toFixed(3)}" cy="${y}" r="5.5" fill="${i===2?"#b56348":"#26778b"}" stroke="white" stroke-width="1.4"/>`);}
 svg.push(t(313,303,"RMSE (MPa)",11,"#647c89",400,"middle"));
 svg.push(l(17,321,450,321),t(17,346,"B   Distinct-mix bootstrap, fixed model",13,"#26526c",700));
 const q=a.group_bootstrap.percentile95_intervals.rmse_mpa,xx=x,yy=377;
 svg.push(l(xx(q[0]),yy,xx(q[1]),yy,"#2b7488",4),l(xx(q[0]),yy-6,xx(q[0]),yy+6,"#2b7488",2),l(xx(q[1]),yy-6,xx(q[1]),yy+6,"#2b7488",2),`<circle cx="${xx(a.overall.rmse_mpa).toFixed(3)}" cy="${yy}" r="6.5" fill="#b46348" stroke="white" stroke-width="1.5"/>`,t(17,383,`${a.overall.rmse_mpa.toFixed(2)} MPa`,12,"#304f61",700));
 svg.push(t(17,407,`95% group-resampling interval: ${q[0].toFixed(2)}–${q[1].toFixed(2)} MPa`,11,"#445f6d"),t(17,426,"No independent physical tests of newly proposed mixes.",10.5,"#667f8b"));
 svg.push("</svg>");return svg.join("\n")+"\n";
}
const target=path.join(dir,"concrete_age_group_error_468pt.svg");
fs.writeFileSync(target,makeSvg(audited),"utf8");
console.log(target);
