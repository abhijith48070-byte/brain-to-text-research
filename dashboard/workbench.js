"use strict";
const data = window.NEURAL_DATA;
const el = id => document.getElementById(id);
let current = 0, revealed = false, concepts = [], serviceAvailable = false;
const examples = {
  slots: ["email", "professor", "available slots", "her class"],
  extension: ["email", "professor", "assignment extension"],
  meeting: ["email", "professor", "request meeting"]
};
function heatmap(signal) {
  const canvas = el("heatmap"), ctx = canvas.getContext("2d");
  const channels = signal[0].length, bins = signal.length;
  const max = Math.max(1, ...signal.flat());
  for (let c = 0; c < channels; c++) for (let t = 0; t < bins; t++) {
    const v = Math.min(1, signal[t][c] / max);
    const r = Math.round(12 + 76*v), g = Math.round(25 + 198*v), b = Math.round(42 + 144*v);
    ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")";
    const x = Math.floor(t*canvas.width/bins), y = Math.floor(c*canvas.height/channels);
    ctx.fillRect(x,y,Math.ceil((t+1)*canvas.width/bins)-x,Math.ceil((c+1)*canvas.height/channels)-y);
  }
}
function showTrial(i) {
  current = (i + data.trials.length) % data.trials.length;
  const t = data.trials[current];
  el("trial").value = String(current);
  el("prediction").textContent = t.prediction;
  el("duration").textContent = data.window_ms + " ms";
  heatmap(t.signal);
  const scores = data.words.map((word,i) => ({word,score:t.scores[i]})).sort((a,b)=>b.score-a.score);
  const min = scores[scores.length-1].score, max = scores[0].score;
  el("scores").replaceChildren();
  scores.forEach((s,i)=>{
    const row=document.createElement("div"); row.className="score";
    const word=document.createElement("span"); word.textContent=s.word;
    const track=document.createElement("div"); track.className="track";
    const fill=document.createElement("div"); fill.className="fill"+(i===0?" top":"");
    fill.style.width=(max===min?100:8+92*(s.score-min)/(max-min))+"%";
    track.append(fill);
    const value=document.createElement("span"); value.textContent=s.score.toFixed(1);
    row.append(word,track,value); el("scores").append(row);
  });
  revealed=false; el("reference").textContent=""; el("reveal").textContent="Reveal reference";
}
data.trials.forEach((t,i)=>{
  const o=document.createElement("option"); o.value=i; o.textContent="Trial "+(i+1)+" / "+data.trials.length;
  el("trial").append(o);
});
el("trial").onchange=()=>showTrial(Number(el("trial").value));
el("prev").onclick=()=>showTrial(current-1);
el("next").onclick=()=>showTrial(current+1);
el("random").onclick=()=>showTrial((current+1+Math.floor(Math.random()*(data.trials.length-1)))%data.trials.length);
el("reveal").onclick=()=>{
  revealed=!revealed;
  const t=data.trials[current];
  el("reference").textContent=revealed?"Reference: "+t.reference+" · "+(t.reference===t.prediction?"Correct":"Incorrect"):"";
  el("reveal").textContent=revealed?"Hide reference":"Reveal reference";
};
function renderConcepts(){
  el("chips").replaceChildren();
  concepts.forEach((c,i)=>{
    const chip=document.createElement("span"); chip.className="chip"; chip.textContent=c;
    const b=document.createElement("button"); b.type="button"; b.textContent="×"; b.setAttribute("aria-label","Remove "+c);
    b.onclick=()=>{concepts.splice(i,1);el("preset").value="custom";renderConcepts();};
    chip.append(b);el("chips").append(chip);
  });
}
function setPreset(name){
  concepts=[...(examples[name]||[])];renderConcepts();
  el("draft").textContent="Your draft will appear here.";
}
el("preset").onchange=()=>setPreset(el("preset").value);
el("add").onsubmit=e=>{
  e.preventDefault();const c=el("concept").value.trim();
  if(c && concepts.length<12 && !concepts.includes(c)){concepts.push(c);el("preset").value="custom";renderConcepts();}
  el("concept").value="";
};
function localDraft(list){
  const s=list.join(" ").toLowerCase();
  if(!s.includes("email")) return "Please include the email intention and relevant details.";
  if(s.includes("slot") && s.includes("class") && s.includes("professor"))
    return "Subject: Class availability\n\nDear Professor,\n\nCould you please let me know if there are any available slots in your class? I would appreciate any information about availability and the next steps.\n\nThank you for your time.\n\nBest regards,\n[Your name]";
  if(s.includes("extension") && s.includes("professor"))
    return "Subject: Assignment extension request\n\nDear Professor,\n\nI would like to request an extension for [assignment]. Could you please let me know whether this would be possible?\n\nThank you for your consideration.\n\nBest regards,\n[Your name]";
  if(s.includes("meeting") && s.includes("professor"))
    return "Subject: Meeting request\n\nDear Professor,\n\nCould we arrange a meeting? Please let me know a convenient time.\n\nThank you for your time.\n\nBest regards,\n[Your name]";
  return "The local template does not recognize this combination. Try a preset or enable optional AI drafting.";
}
el("generate").onclick=async()=>{
  if(!concepts.length){el("draft").textContent="Add at least one concept first.";return;}
  if(!el("llm").checked){el("draft").textContent=localDraft(concepts);return;}
  if(!serviceAvailable){el("draft").textContent="The optional drafting service is unavailable.";return;}
  el("generate").disabled=true;el("draft").textContent="Generating…";
  try{
    const r=await fetch("/api/draft",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({concepts})});
    const j=await r.json();if(!r.ok)throw Error(j.error||"Draft request failed.");
    el("draft").textContent=j.draft;
  }catch(e){el("draft").textContent="Draft failed: "+e.message;}
  finally{el("generate").disabled=false;}
};
async function checkService(){
  try{
    if(location.protocol==="file:")throw Error();
    const r=await fetch("/api/status");if(!r.ok)throw Error();
    const j=await r.json();serviceAvailable=!!j.configured;
    el("llm").disabled=!serviceAvailable;
    el("service").textContent=serviceAvailable?"AI drafting available · "+j.model:"Local templates active. Set OPENAI_API_KEY to enable AI drafting.";
  }catch(e){el("service").textContent="Local templates active. Start dashboard_server.py for optional AI drafting.";}
}
showTrial(0);setPreset("slots");checkService();

// A deliberately assigned codebook links classifier outputs to draft concepts.
const codebook = {ban:"email", choice:"professor", day:"her class", feel:"ask", kite:"available slots", though:"request meeting", were:"assignment extension"};
let sequence = [];
function renderCodebook(){
  el("codebook").replaceChildren();
  data.words.forEach(word=>{
    const row=document.createElement("label");row.className="row";
    const name=document.createElement("span");name.textContent=word+" → ";
    const input=document.createElement("input");input.value=codebook[word];input.maxLength=80;
    input.setAttribute("aria-label","Meaning for "+word);
    input.oninput=()=>{codebook[word]=input.value.trim();};
    row.append(name,input);el("codebook").append(row);
  });
}
function renderSequence(){
  el("sequence").replaceChildren();
  if(!sequence.length){el("sequence").textContent="No words selected yet.";return;}
  sequence.forEach((word,i)=>{
    const chip=document.createElement("span");chip.className="chip";chip.textContent=word;
    const b=document.createElement("button");b.textContent="×";b.type="button";b.setAttribute("aria-label","Remove "+word);
    b.onclick=()=>{sequence.splice(i,1);renderSequence();};chip.append(b);el("sequence").append(chip);
  });
}
el("appendWord").onclick=()=>{
  if(sequence.length>=12){el("sequenceStatus").textContent="The sequence is limited to 12 words.";return;}
  sequence.push(data.trials[current].prediction);renderSequence();
  el("sequenceStatus").textContent="Added the current trial's predicted word.";
};
el("clearSequence").onclick=()=>{sequence=[];renderSequence();el("sequenceStatus").textContent="Sequence cleared.";};
el("exampleSequence").onclick=()=>{
  const words=["ban","choice","feel","day","kite"];
  const missing=words.filter(w=>!data.trials.some(t=>t.prediction===w));
  if(missing.length){el("sequenceStatus").textContent="No held-out prediction for: "+missing.join(", ");return;}
  sequence=words.map(w=>data.trials.find(t=>t.prediction===w).prediction);
  renderSequence();el("sequenceStatus").textContent="Curated example from separate held-out trials. These were not one continuous thought.";
};
el("useSequence").onclick=()=>{
  if(!sequence.length){el("sequenceStatus").textContent="Add at least one predicted word first.";return;}
  concepts=[...new Set(sequence.map(w=>codebook[w]).filter(Boolean))];
  el("preset").value="custom";renderConcepts();
  el("draft").textContent="Concepts are ready. Click Generate draft.";
  el("sequenceStatus").textContent="Mapped predicted words to the concepts below using the editable codebook.";
};
renderCodebook();renderSequence();
