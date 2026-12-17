import { test } from "node:test";
import assert from "node:assert/strict";
import { singleCardCandidate } from "../src/lib/gpuInventory.ts";

const v100 = {name:"Tesla V100-SXM2-32GB",gpu_uuid:"GPU-0",index:0,vram_free_mib:31000,vram_total_mib:32768,utilization_pct:0};
const rtx = {name:"NVIDIA GeForce RTX 4070",gpu_uuid:"GPU-1",index:1,vram_free_mib:11500,vram_total_mib:12288,utilization_pct:0};
const plan = {engine_id:"standard",available:true,offload_mode:"full_gpu",parallel_slots:1,vram_est_gib:2};
test("prefer the faster 4070 for a small model on this pair", () => {
  assert.equal(singleCardCandidate([v100,rtx], plan),rtx);
  assert.equal(singleCardCandidate([rtx,v100], plan),rtx);
});
test("prefer V100 when 27B fits only there", () => {
  assert.equal(singleCardCandidate([v100,rtx],{...plan,vram_est_gib:18}),v100);
});
test("avoid oversubscription or overriding multi-worker runtimes", () => {
  for(const overrides of [{vram_est_gib:31},{parallel_slots:2},{available:false},{engine_id:"vllm"},{offload_mode:"dense_split"},{vram_est_gib:NaN}])
    assert.equal(singleCardCandidate([v100,rtx],{...plan,...overrides}),undefined);
  assert.equal(singleCardCandidate([v100,{...rtx,utilization_pct:80}],plan),v100);
});
