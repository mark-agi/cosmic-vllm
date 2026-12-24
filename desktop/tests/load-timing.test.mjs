import {test} from "node:test";
import assert from "node:assert/strict";
import { loadDuration, remainingLabel, timingDetail, backendName } from "../src/lib/loadTiming.ts";

test("history shows minutes and seconds and attributes the estimate", () => {
  const s = {load_remaining_s: 499.2,load_elapsed_s: 60.2, load_eta_source:'history'};
  assert.equal(remainingLabel(s),'预计还需 8 分 20 秒');
  assert.equal(remainingLabel(s,true),'约 8 分 20 秒');
  assert.match(timingDetail(s),/已用 1 分钟 · 依据本机/);
  assert.equal(loadDuration(0.8),'1 秒');
});
test("do not display a deadline as time to readiness", () => {
  const s = {load_remaining_s: null, load_timeout_remaining_s: 120, load_eta_source:'overdue'};
  assert.match(remainingLabel(s),/超出预估/);
  assert.equal(timingDetail(s),'距等待上限 2 分钟');
  assert.equal(remainingLabel({}),'正在估算剩余时间');
  assert.equal(remainingLabel({load_remaining_s:0}),'正在估算剩余时间');
  assert.equal(remainingLabel({load_remaining_s:496,load_eta_source:'cold'}),'预计还需 8 分 20 秒');
});
test("display actual drivers for shared modes", () => {
  assert.equal(backendName("universe_core"), "Cosmic 压缩引擎");
  assert.equal(backendName("compress_core"), "Cosmic 均衡引擎");
  assert.equal(backendName("turbo_core"), "Cosmic 极速引擎");
  assert.equal(backendName("cosmic_apple_mlx"), "Cosmic 苹果极速引擎");
  assert.equal(backendName("native_cuda_core"), "Cosmic 原生推理核");
  assert.equal(backendName("vllm_core"), "Cosmic 并发推理核");
  assert.equal(backendName("unknown"), "");
});
