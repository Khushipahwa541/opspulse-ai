// Dependency-free functional smoke test; mocks the DOM/canvas interface.
// No claim of visual/browser rendering coverage.
const fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../web/OpsPulse-AI.html'),'utf8');
const nodes=new Map();
function element(id){
 if(!nodes.has(id))nodes.set(id,{id,textContent:'',innerHTML:'',value:'',style:{},className:'',dataset:{},disabled:false,addEventListener(){},querySelectorAll(){return[]},classList:{toggle(){}},getBoundingClientRect(){return{width:700,height:230}},getContext(){return new Proxy({},{get:()=>()=>{}})}});
 return nodes.get(id);
}
for(const id of ['model-data','metrics-data','scenarios-data']){
 element(id).textContent= new RegExp('<script id="'+id+'" type="application/json">([\\s\\S]*?)</script>').exec(html)[1];
}
element('service').value='Checkout';element('preset').value='latency';
const document={getElementById:element,querySelectorAll:()=>[]};
const ctx=vm.createContext({document,window:{addEventListener(){},devicePixelRatio:1},console,Math,Number,JSON,setInterval,clearInterval,setTimeout});
const script=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].at(-1)[1];
vm.runInContext(script,ctx);
assert.notEqual(element('k-risk').textContent,'—');
const result=vm.runInContext('risk(features(presets.latency))',ctx);
assert.ok(Math.abs(result-0.2468887581274938)<1e-11);
vm.runInContext('step();renderEval();',ctx);
assert.ok(element('eval-kpis').innerHTML.includes('37/49'));
vm.runInContext('for(let j=0;j<3;j++)for(let i=0;i<6;i++)$("i-"+j+"-"+i).value=String(presets.latency[j][i]);runLab()',ctx);
assert.equal(element('lab-risk').textContent,'24.7%');
element('i-2-2').value='101';vm.runInContext('runLab()',ctx);
assert.ok(element('lab-message').textContent.includes('must be between'));
console.log('PASS: offline model parity, monitor, evaluation, inference lab, invalid input.');
