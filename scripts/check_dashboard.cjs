const vm=require('node:vm'),fs=require('fs'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[2]||'runs/demo/episode_0001/review.html','utf8');
const data=html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const ids=new Map();
const g=new Proxy({}, {get:(t,k)=>t[k]||(typeof k==='symbol'?undefined:()=>{})});
function el(tag) {return {tag, children:[],style:{},dataset:{},textContent:"",classList:{toggle(){}},append(...x){this.children.push(...x)},replaceChildren(){this.children=[]},addEventListener(k,fn){this[k]=fn},pause(){},getBoundingClientRect(){return{width:600,height:180}},getContext(){return g}}}
const document={getElementById(id){if(!ids.has(id))ids.set(id,el(id));return ids.get(id)},createElement:el};
document.getElementById('data').textContent=data;
const window={devicePixelRatio:1,addEventListener(){}};
vm.runInNewContext(js,{document,window});
assert.equal(ids.get('stats').children.length,4);assert.equal(ids.get('detail').children.length,6);
assert.equal(ids.get('frame').textContent,'1 / 300');
ids.get('next').onclick();assert.equal(ids.get('frame').textContent,'2 / 300');assert.equal(ids.get('video').currentTime,.1);
ids.get('prev').onclick();assert.equal(ids.get('frame').textContent,'1 / 300');
ids.get('timeline').children[1].onclick();assert.notEqual(ids.get('video').currentTime,0);
console.log('PASS document-data and interaction smoke test (mock DOM; no visual/browser playback check).');
