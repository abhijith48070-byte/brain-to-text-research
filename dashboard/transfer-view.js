"use strict";
const sets=window.TRANSFER_RESULTS;
const get=id=>document.getElementById(id);
let key="dec",index=0,shown=false;
const pct=x=>(x*100).toFixed(1)+"%";
function render(){
  const set=sets[key],s=set.stats,t=set.examples[index];
  get("old").textContent=pct(s.previous_wer);get("new").textContent=pct(s.transfer_wer);
  const d=s.delta_wer*100;get("delta").textContent=(d>0?"+":"")+d.toFixed(1);
  get("detail").textContent=s.trials+" trials · "+s.reference_words+" reference words · Transfer shuffled "+pct(s.transfer_shuffled_wer)+" · Trial bootstrap interval "+s.trial_bootstrap_95_interval.map(v=>(v*100).toFixed(1)).join(" to ")+" points";
  get("trial").value=String(index);get("previous").textContent=t.previous||"[empty]";
  get("transfer").textContent=t.transfer||"[empty]";get("reference").hidden=true;
  get("reference").textContent="";shown=false;get("reveal").textContent="Reveal reference";
}
function selectSet(k){
  key=k;index=0;get("trial").replaceChildren();
  sets[key].examples.forEach((_,i)=>{const o=document.createElement("option");o.value=i;o.textContent="Trial "+(i+1);get("trial").append(o);});
  render();
}
Object.entries(sets).forEach(([k,v])=>{const o=document.createElement("option");o.value=k;o.textContent=v.label;get("set").append(o);});
get("set").onchange=()=>selectSet(get("set").value);
get("trial").onchange=()=>{index=Number(get("trial").value);render();};
get("prev").onclick=()=>{index=(index+sets[key].examples.length-1)%sets[key].examples.length;render();};
get("next").onclick=()=>{index=(index+1)%sets[key].examples.length;render();};
get("reveal").onclick=()=>{shown=!shown;get("reference").hidden=!shown;get("reference").textContent=shown?"Reference: "+sets[key].examples[index].reference:"";get("reveal").textContent=shown?"Hide reference":"Reveal reference";};
selectSet(key);
