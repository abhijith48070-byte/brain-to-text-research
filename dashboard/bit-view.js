"use strict";
const sets=window.BIT_RESULTS,get=id=>document.getElementById(id);
const labels={previous:"Earlier local model",pretrained:"Pretrained BIT",adapted:"Fine-tuned BIT",
  beam:"BIT candidate beam",qwen:"BIT + Qwen",oracle:"Best candidate (reference oracle)",shuffled:"Shuffled Qwen baseline"};
let key="dec",index=0,shown=false;
const pct=v=>(v*100).toFixed(1)+"%";
function render(){
  const s=sets[key],t=s.examples[index];
  get("trial").value=String(index);
  for(const k of ["pretrained","adapted","beam","qwen"])get(k).textContent=t[k]||"[empty]";
  get("count").textContent=t.candidates+" candidates";
  get("reference").hidden=true;get("reference").textContent="";shown=false;
  get("reveal").textContent="Reveal reference";
}
function select(k){
  key=k;index=0;const s=sets[k];get("metrics").replaceChildren();get("trial").replaceChildren();
  for(const [name,value] of Object.entries(s.metrics)){
    const row=document.createElement("div");row.className="metric";
    const strong=document.createElement("strong");strong.textContent=pct(value);
    const title=document.createElement("span");title.textContent=labels[name];
    const track=document.createElement("div");track.className="track";
    const fill=document.createElement("div");fill.className="fill";fill.style.width=Math.min(100,value*100/1.5)+"%";
    track.append(fill);row.append(strong,title,track);get("metrics").append(row);
  }
  s.examples.forEach((_,i)=>{const o=document.createElement("option");o.value=i;o.textContent="Trial "+(i+1);get("trial").append(o);});
  render();
}
Object.entries(sets).forEach(([k,v])=>{const o=document.createElement("option");o.value=k;o.textContent=v.label;get("set").append(o);});
get("set").onchange=()=>select(get("set").value);
get("trial").onchange=()=>{index=Number(get("trial").value);render();};
get("prev").onclick=()=>{index=(index+sets[key].examples.length-1)%sets[key].examples.length;render();};
get("next").onclick=()=>{index=(index+1)%sets[key].examples.length;render();};
get("reveal").onclick=()=>{shown=!shown;get("reference").hidden=!shown;get("reference").textContent=shown?"Reference: "+sets[key].examples[index].reference:"";get("reveal").textContent=shown?"Hide reference":"Reveal reference";};
select(key);
