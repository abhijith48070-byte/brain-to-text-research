"use strict";
const result=window.GENERAL_RESULTS;
const get=id=>document.getElementById(id);
let index=0, shown=false;
function render(){
  const t=result.examples[index];
  get("trial").value=String(index);
  get("greedy").textContent=t.prediction||"[empty prediction]";
  get("beam").textContent=t.beam||"[empty prediction]";
  get("phoneme").textContent=t.phoneme||"[empty prediction]";
  get("reference").hidden=true;get("reference").textContent="";
  shown=false;get("reveal").textContent="Reveal reference";
}
if(result && result.examples.length){
  const pct=x=>(100*x).toFixed(1)+"%";
  get("wer").textContent=pct(result.metrics.word_error_rate);
  get("beamWer").textContent=pct(result.trigram_beam_metrics.word_error_rate);
  get("shuffle").textContent=pct(result.shuffled_baseline.word_error_rate);
  if(result.phoneme_metrics)get("phoneWer").textContent=pct(result.phoneme_metrics.word_error_rate);
  result.examples.forEach((t,i)=>{
    const option=document.createElement("option");option.value=i;option.textContent="Trial "+(i+1)+" / "+result.examples.length;get("trial").append(option);
  });
  get("trial").onchange=()=>{index=Number(get("trial").value);render();};
  get("prev").onclick=()=>{index=(index+result.examples.length-1)%result.examples.length;render();};
  get("next").onclick=()=>{index=(index+1)%result.examples.length;render();};
  get("reveal").onclick=()=>{shown=!shown;get("reference").hidden=!shown;get("reference").textContent="Reference: "+result.examples[index].reference;get("reveal").textContent=shown?"Hide reference":"Reveal reference";};
  render();
}
