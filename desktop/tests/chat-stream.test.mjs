import test from "node:test";
import assert from "node:assert/strict";
import { readCompletion, completedTurns, chatRequestError } from "../src/lib/chatStream.ts";

const data = body => 'data: ' + JSON.stringify(body) + '\n\n';
const part = (delta, end = null) => data({choices:[{delta,finish_reason:end}]});
const text = value => part({content: value});
const done = "data: [DONE]\n\n";
const stream = (input, stride = 65536, stayOpen = false, cancel) => new ReadableStream({
  start(c) {
    const bytes = new TextEncoder().encode(input);
    for (let i=0;i<bytes.length;i+=stride) c.enqueue(bytes.slice(i,i+stride));
    if (!stayOpen) c.close();
  },
  cancel,
});
const run = (input, stride) => readCompletion(stream(input,stride), 125, ()=>{}, ()=>211);
for (const stride of [1,2,3,4,7,19,31,45,8192]) {
  test("split UTF-8 and CRLF chunks, byte stride "+stride,async()=>{
    const result = await run((":keepalive\n\n" + part({role:"assistant"}) +
      part({reasoning_content:"思考。"}) + text("春、夏、") + text("秋、冬。🍂") +
      part({},"stop") + data({usage:{completion_tokens:12},choices:[]}) +
      data({timings:{predicted_per_second:44.956,predicted_n:11}}) + done).replaceAll("\n","\r\n"),stride);
    assert.equal(result.content,"春、夏、秋、冬。🍂");
    assert.equal(result.reasoning,"思考。");
    assert.equal(result.tokens,12);
    assert.equal(result.ttftMs,86);
    assert.equal(result.tps,45);
  });
}
test("no fabricated speed or tokens when events contain text alone",async()=>{
  const result=await run(text("ABC中文123")+"data: [DONE]");
  assert.equal(result.tokens,undefined);
  assert.equal(result.tps,undefined);
});
test("tiny output never implies stable decode speed",async()=>{
  const result=await run(text("中国")+data({timings:{predicted_per_second:9032,predicted_n:1}})+done);
  assert.equal(result.tokens,1);
  assert.equal(result.tps,undefined);
});
test("stream with engine count but no rate",async()=>{
  const result=await run(text("内容")+data({usage:{completion_tokens:28}})+done);
  assert.equal(result.tokens,28);
  assert.equal(result.tps,undefined);
});
test("invalid metrics are not rendered",async()=>{
  const r=await run(text("ok")+data({usage:{completion_tokens:"n/a"},timings:{predicted_per_second:-2,predicted_n:1.44}})+done);
  assert.equal(r.tps,undefined);
  assert.equal(r.tokens,undefined);
});
test("several updates arrive together and no extra newline follows stop",async()=>{
  const r=await run((text("12")+part({content:"34"},"length")).trimEnd());
  assert.equal(r.content,"1234");
});
test("DONE stops reading a socket kept alive by the reverse proxy",{timeout:1200},async()=>{
  let cancelled=false;
  const result=await readCompletion(stream(text("ok")+done,16,true,()=>{cancelled=true}),1,()=>{});
  assert.equal(result.content,"ok");
  assert(cancelled);
});
for (const [name,input,pattern] of [
  ["zero tokens",done,/正文/],["empty text",text(" ")+done,/正文/],
  ["reason only",part({reasoning_content:"想"})+done,/正文/],
  ["unfinished reply",text("半句"),/提前断开/],
  ["broken JSON",text("半句")+"data: {bad}\n\n"+done,/不完整/],
  ["error after content",text("半句")+data({error:{message:"private-path"}})+done,/推理中断/],
]) {
  test("failed stream: "+name,async()=>{
    const published=[];
    await assert.rejects(()=>readCompletion(stream(input),1,s=>published.push(s)),pattern);
    if (input.includes("半句")) assert.equal(published.at(-1).content,"半句");
    assert(!JSON.stringify(published).includes("private-path"));
  });
}
test("incomplete turns don't enter follow-ups",()=>{
  const user={role:'user',content:'question'}, assistant={role:'assistant',content:'ok'};
  const messages=[user,assistant,user,{...assistant,failure:'error'},user,{...assistant,content:""},
                  user,{...assistant,content:'partial',failure:'stopped'}];
  assert.deepEqual(completedTurns(messages),[user,assistant]);
  assert.equal(messages.length,8);
});
for (const [code,expect] of [[401,"授权"],[403,"授权"],[429,"稍后"],[503,"就绪"],[413,"过大"],[502,"502"]]) {
  test("HTTP "+code+" does not reflect sensitive raw response",()=>{
    const msg=chatRequestError(code,"<b>private-path</b>");
    assert(!msg.includes("private-path"));
    assert(msg.includes(expect));
  });
}
test("typed empty completion helps diagnose errors",()=>{
  assert.match(chatRequestError(502,JSON.stringify({error:{type:"empty_completion",message:"secret"}})),/正文/);
});
