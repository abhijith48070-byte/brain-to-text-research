const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const assert=require("node:assert/strict");
class Element{
 constructor(){this.children=[];this.style={};this.value="";this.textContent="";}
 append(...x){this.children.push(...x);}
 replaceChildren(){this.children=[];}
}
const els=new Map();
const document={getElementById(id){if(!els.has(id))els.set(id,new Element());return els.get(id);},createElement(){return new Element();}};
const ctx=vm.createContext({window:{},document});
for(const file of ["bit-results.js","bit-view.js"])
 vm.runInContext(fs.readFileSync(path.join(__dirname,"dashboard",file),"utf8"),ctx);
const get=id=>document.getElementById(id);
assert.ok(get("metrics").children.length);
get("reveal").onclick();assert.match(get("reference").textContent,/Reference:/);
get("set").value="jan";get("set").onchange();
assert.ok(get("qwen").textContent);
get("next").onclick();assert.equal(get("reference").hidden,true);
console.log("BIT dashboard checks passed.");
