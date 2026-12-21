import { test } from "node:test";
import assert from "node:assert/strict";
import { runLabel, description, reportText, isBusy } from "../src/lib/hardwareDiagnostics.ts";

const keys = ["cpu","memory","health","disk","board"];
const sample = (states) => ({
  state:"completed", scope:"all", volume:"models", started_at:1800000000, elapsed_ms:2453,
  steps:keys, results:states.map((status,i)=>({key:keys[i],status,summary:"抽样",metrics:[{label:"容量",value:"64 MiB"}],detail:"仅抽测"}))
});
test("summary does not count missing readings as healthy",()=>{
  const job=sample(["passed","passed","limited","skipped","warning"]);
  assert.equal(runLabel(job),"2 项通过 · 1 项需复查 · 2 项未确认");
  assert.match(reportText(job),/硬盘状态　信息有限/);
  assert.match(reportText(job),/容量 64 MiB/);
  assert.match(description(job),/模型下载盘读写 · 2.45 秒/);
  assert.equal(runLabel(sample(keys.map(()=>"passed"))),"5 项通过");
  assert.equal(runLabel(sample(["passed"])),"结果不完整");
});
test("interrupted runs show partial results and don't suggest a retry",()=>{
  const base=sample(["passed","failed"]);
  assert.match(runLabel({...base,state:"running",current:"board"}),/主板状态/);
  assert.equal(isBusy({state:"stopping"}),true);
  assert.equal(isBusy({state:"idle"}),false);
  const stopped={...base,state:"cancelled"};
  assert.match(runLabel(stopped),/已停止 · 完成 2\/5 项/);
  assert.match(reportText(stopped),/内存读写　异常/);
  assert.equal(reportText(stopped).match(/未完成/g).length,3);
  assert.doesNotMatch(description({...base,scope:"cpu",steps:["cpu"]}),/盘读写/);
});
test("guest without a clock does not show a fictitious date",()=>{
  assert.match(description({...sample([]),started_at:1}), /时间未同步/);
});

test("GPU report names the selected card and does not count an unavailable check as passed", () => {
  const result = {...sample(["skipped"]), steps:["dcgm"], scope:"dcgm", gpu_index:0};
  result.results[0].key="dcgm";
  assert.match(reportText(result), /NVIDIA DCGM自检 · GPU 0/);
  assert.match(reportText(result), /0 项通过 · 1 项未确认/);
  assert.match(reportText(result), /显存与核心　未测/);
});
