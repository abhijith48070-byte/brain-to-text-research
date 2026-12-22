const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const assert=require("node:assert/strict");
class Element {
  constructor(){this.children=[];this.value="";this.textContent="";}
  append(x){this.children.push(x);}
  replaceChildren(){this.children=[];}
}
const elements=new Map();
const document={getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},createElement(){return new Element();}};
const context=vm.createContext({window:{},document});
for(const file of ["transfer-results.js","transfer-view.js"])
  vm.runInContext(fs.readFileSync(path.join(__dirname,"dashboard",file),"utf8"),context);
const get=id=>document.getElementById(id);
assert.equal(get("old").textContent,"117.3%");
assert.equal(get("new").textContent,"113.3%");
get("reveal").onclick();assert.match(get("reference").textContent,/Reference:/);
get("set").value="mar";get("set").onchange();
assert.equal(get("new").textContent,"116.9%");
get("next").onclick();assert.equal(get("reference").hidden,true);
console.log("Transfer dashboard checks passed.");
