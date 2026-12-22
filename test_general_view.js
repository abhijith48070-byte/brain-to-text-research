const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const assert=require("node:assert/strict");
class Element {
  constructor(){this.children=[];this.value="";this.textContent="";}
  append(x){this.children.push(x);}
}
const elements=new Map();
const document={getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},createElement(){return new Element();}};
const context=vm.createContext({window:{},document});
for(const file of ["general-results.js","general-view.js"])
  vm.runInContext(fs.readFileSync(path.join(__dirname,"dashboard",file),"utf8"),context);
const get=id=>document.getElementById(id);
assert.equal(get("wer").textContent,"102.8%");
assert.equal(get("phoneWer").textContent,"114.3%");
assert.ok(get("greedy").textContent);
get("reveal").onclick();
assert.match(get("reference").textContent,/Reference:/);
get("next").onclick();
assert.equal(get("reference").hidden,true);
console.log("General dashboard checks passed.");
