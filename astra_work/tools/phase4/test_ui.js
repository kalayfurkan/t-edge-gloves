// Exercise the live block with browser-like serial and split BLE notifications.
const assert=require("node:assert/strict");
const fs=require("node:fs"), vm=require("node:vm");
const js=fs.readFileSync("web/sign_recorder.html","utf8").split("<script>")[1].split("</script>")[0];
new vm.Script(js);
class Node {
  constructor(){this.style={};this.children=[];}
  appendChild(c){this.children.push(c);}
  replaceChildren(){this.children.length=0;}
}
const nodes={}, $=id=>nodes[id]??=new Node();
const output=[];
let body;
const ctx=vm.createContext({$,LINK:{kind:"usb"},R:{},G:{},S:{lastRx:performance.now()},SERVER:{on:true},
  document:{createElement:()=>new Node()},performance,TextEncoder,TextDecoder,setTimeout,clearTimeout,
  cal:{open:Array(5).fill(1.5),closed:Array(5).fill(1)},fmap:[4,1,0,2,3],stopPlayer(){},hideBanner(){},
  port:{writable:{getWriter:()=>({write:v=>output.push(new TextDecoder().decode(v).trim()),releaseLock(){}})}},
  handleLine:line=>ctx.edgeMessage(line.split(",")),wait:async()=>{},
  fetch:async(url,opts)=>{
    assert.equal(url,"/api/live");
    body=JSON.parse(opts.body);
    return {json:async()=>({accepted:true,top5:[{word:"water",probability:1}],score:0,threshold:1,inference_ms:5})};
  }});
vm.runInContext(js.slice(js.indexOf("// === Board-timed"),js.indexOf("// === End board"))+"\nthis.board=EDGE;",ctx);
const ble=text=>ctx.edgeNotify({target:{value:new TextEncoder().encode(text)}});
(async()=>{
  $("edgeMode").value="manual";
  $("edgeEngine").value="both";
  ctx.edgeMode();
  await ctx.edgeToggle();
  assert.deepEqual(output.map(x=>x.split(",")[0]),["CANCEL","CAL"]);
  ctx.handleLine("E,CAL,OK");
  const id=ctx.board.id;
  assert.equal(output[2],"START,"+id+",EDGE");
  ctx.handleLine("E,STATE,CAPTURING,"+id+",stamp,1");
  for(let i=0;i<24;i++) ctx.edgeFrame(40+i,1000+i*8,[5,4,3,2,1],[0,0,0],[1,0,0,0]);
  await ctx.edgeToggle();
  assert.equal(output.at(-1),"STOP");
  const result="E,RESULT,"+id+",42,20,152,987,81000,1,0.1,0.5,water,0.92,milk,0.05,why,0.02,yes,0.01,we,0\n";
  ble(result.slice(0,40)); ble(result.slice(40));
  ctx.handleLine("E,STATE,IDLE,"+id+",stamp,1");
  await new Promise(r=>setImmediate(r));
  assert.equal(body.frames.length,20);
  assert.equal(body.frames.at(-1)[0],152);
  assert.deepEqual(body.frames[0].slice(1,6),[1,4,5,3,2]);
  assert.equal(body.snapshot,"stamp");
  assert.equal($("edgeResults").children.length,2);
  assert.equal(ctx.board.active,false);
  $("edgeMode").value="auto"; $("edgeEngine").value="pc"; ctx.edgeMode();
  await ctx.edgeToggle(); ctx.handleLine("E,CAL,OK");
  assert.equal(output.at(-1),"AUTO,"+ctx.board.id+",PC");
  ctx.handleLine("E,STATE,WAIT_FOR_RETURN,"+ctx.board.id+",stamp,1");
  assert.match($("edgeHint").textContent,/flat/);
  await ctx.edgeToggle();
  assert.equal(output.at(-1),"CANCEL");
  ctx.edgeReset("bye");
  console.log("Live USB controls, BLE reassembly, comparison boundaries and automatic mode passed");
})().catch(e=>{console.error(e);process.exitCode=1});
