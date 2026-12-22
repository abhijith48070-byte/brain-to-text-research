// Offline interaction checks using a minimal document stand-in.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const path = require("node:path");
class Element {
  constructor(){this.children=[];this.style={};this.textContent="";this.value="";}
  append(...items){this.children.push(...items);}
  replaceChildren(...items){this.children=items;this.textContent="";}
  setAttribute(){}
  getContext(){return {fillRect(){}};}
}
const elements = new Map();
const document = {
  getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
  createElement(){return new Element();}
};
const context=vm.createContext({window:{},document,location:{protocol:"file:"},Math,console});
for(const file of ["neural-data.js","workbench.js"])
  vm.runInContext(fs.readFileSync(path.join(__dirname,"dashboard",file),"utf8"),context);
const get=id=>document.getElementById(id);
assert.ok(get("prediction").textContent);
get("appendWord").onclick();
assert.equal(get("sequence").children.length,1);
get("clearSequence").onclick();
get("exampleSequence").onclick();
assert.equal(get("sequence").children.length,5);
get("useSequence").onclick();
get("generate").onclick();
assert.match(get("draft").textContent,/available slots in your class/);
get("next").onclick();
get("reveal").onclick();
assert.match(get("reference").textContent,/Reference:/);
console.log("Workbench interaction checks passed.");
