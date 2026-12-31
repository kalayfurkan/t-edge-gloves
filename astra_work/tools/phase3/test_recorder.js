// Execute the recorder functions from the test server with a small DOM stand-in.
const assert = require("node:assert/strict");
const vm = require("node:vm");
const [, , origin, word, name] = process.argv;
class Element {
  constructor() { this.children = []; this.style = {}; }
  replaceChildren(...xs) { this.children = xs; }
  appendChild(x) { this.children.push(x); }
  set textContent(x) { this.children = [x]; }
  get textContent() { return this.children.map(x => typeof x === "string" ? x : x.textContent).join(""); }
}
(async function () {
  const page = await (await fetch(origin+"/sign_recorder.html")).text();
  const js = page.split("<script>")[1].split("</script>")[0];
  new vm.Script(js);
  const part = (a,b) => {
    const i=js.indexOf(a), j=js.indexOf(b,i+1);
    assert(i>=0 && j>i, a);
    return js.slice(i,j);
  };
  const nodes = {};
  const $ = id => nodes[id] ??= new Element();
  const ctx = vm.createContext({ $, document:{createElement:()=>new Element()}, performance,
    SERVER:{on:true}, LINK:{ask:false}, R:{on:true, frames:[],lost:0,maxGap:0}, P:{},
    fetch:(url,opts)=>fetch(origin+url,opts), captureFrame(){}, logLine(){} });
  vm.runInContext([
    part("const READ_FAIL","const TOL_OPEN"),
    part("function median(","// ==="),
    part("function qrot(","// ==="),
    part("let fmap =", "const cal ="),
    part("const S = { win:", "// ==="),
    part("function parseCsv(", "// ==="),
    part("function showBanner(", "// ===")
  ].join("\n"),ctx);
  const csv = await (await fetch(origin+"/rec/"+word+"/"+name)).text();
  const frames = ctx.parseCsv(csv);
  frames.forEach((f,i) => ctx.handleLine(["D",i,f.t_ms,...[2,1,3,4,0].map(k=>f.uv[k]),
    -999999,-999999,-999999,...f.acc,...f.q,f.sgam,f.flags,0].join(",")));
  assert.equal(ctx.R.frames.length,frames.length);
  assert.equal(ctx.R.lost,0);
  frames.forEach((f,i) => assert.deepEqual([...ctx.R.frames[i].uv],[...f.uv]));
  const take = ctx.P.take = {word,name};
  ctx.showBanner("Saved", "Test", []);
  await ctx.predictSaved(take,true);
  const text = $("playPrediction").textContent;
  assert.match(text,/Accepted|Low confidence/);
  assert.equal(text,$("bannerPrediction").textContent);
  assert.equal(text.match(/%/g).length,4);
  ctx.showBanner("Calibration","",[]);
  await ctx.predictSaved(take,false);
  assert.equal($("bannerPrediction").textContent,"");
  assert.equal(text,$("playPrediction").textContent);
  // UI state check only. Simulate a rejection with a strong closed-set winner.
  ctx.fetch = async () => ({ok:true,json:async () => ({
    predicted_word:word,top5:[{word,probability:.99}],accepted:false,
    score:1.2,threshold:.9,inference_ms:1
  })});
  await ctx.predictSaved(take,true);
  assert.match($("playPrediction").textContent,/Low confidence \/ unknown/);
  assert.equal($("playPrediction").textContent,$("bannerPrediction").textContent);
  let resolve;
  ctx.fetch = () => new Promise(r => {resolve=r});
  const pending = ctx.predictSaved(take,false);
  ctx.P.take = {};
  $("playPrediction").textContent="Next";
  resolve({ok:false,json:async()=>({error:"late"})});
  await pending;
  assert.equal($("playPrediction").textContent,"Next");
  console.log("Replayed",frames.length,"frames and checked both readouts",text);
})().catch(e=>{console.error(e);process.exitCode=1});
