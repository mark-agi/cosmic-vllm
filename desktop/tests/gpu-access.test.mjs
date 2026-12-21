import test from "node:test";
import assert from "node:assert/strict";
import {assignedVramGiB, gpuInventoryKey, gpuTools, inferenceCards} from "../src/lib/gpuInventory.ts";
const gpus = [{index:0,name:"Tesla V100",compute_available:true},{index:1,name:"RTX 4070"},{index:2,name:"offline",compute_available:false}];
for(const [scope,expected] of [
  [undefined,[0,1]], [[],[]], [[1],[1]], [[0],[0]], [[1,0],[1,0]], [[1,1,2,5],[1]],
]){
  test("selectable boards preserve scope "+JSON.stringify(scope),()=>{
    const origin=JSON.stringify(gpus);
    const hw={gpus,launch_gpu_indices:scope};
    assert.deepEqual(inferenceCards(hw).map(g=>g.index),expected);
    assert.equal(JSON.stringify(gpus),origin);
  });
}
test("changing assignment invalidates a stale preview, telemetry alone does not",()=>{
  const k=(ids,load=0)=>gpuInventoryKey("linux",{gpus:gpus.map(g=>({...g,utilization_pct:load})),launch_gpu_indices:ids});
  assert.notEqual(k([0]),k([1]));
  assert.notEqual(k([0,1]),k([1,0]));
  assert.notEqual(k([]),k(undefined));
  assert.equal(k([1],0),k([1],86));
});
test("CUDA restriction does not apply to Metal",()=>{
  const metal={index:0,name:"Apple M1",unified_memory:true};
  assert.deepEqual(inferenceCards({gpus:[metal],is_apple_silicon:true,launch_gpu_indices:[]}),[metal]);
});
test("model capacity is restricted to the assigned physical devices", () => {
  const snapshot = {total_vram_gib: 44, gpus: gpus.map((g,i) => ({...g, vram_total_mib: i ? 12288 : 32768}))};
  assert.equal(assignedVramGiB(snapshot), 44);
  for (const [ids, gib] of [[[1],12],[[0],32],[[],0],[[1,1,2],12],[[1,0],44]]) {
    assert.equal(assignedVramGiB({...snapshot, launch_gpu_indices: ids}), gib);
  }
});

const boards = [{...gpus[0],volta_revive_supported:true},{...gpus[1],gpu_unlock_supported:true}];
for (const [edition, ids, supported, expected] of [
  ["macos", [0], true, [false,false,false]], ["windows", [1], true, [false,false,false]],
  ["windows", [0], false, [true,false,false]], ["linux", [1], false, [false,false,true]],
  ["linux", [0], true, [true,true,false]], ["linux", [], false, [false,false,false]],
]) {
  test(edition+" filters hardware tools on assigned cards "+JSON.stringify(ids), () => {
    const t = gpuTools(edition,{gpus:boards,launch_gpu_indices:ids},supported,{hardware_supported:true});
    assert.deepEqual([t.volta,t.hyper,t.showUnlock],expected);
  });
}
test("disabled cards never hide a host rollback and pending is distinct from loaded", () => {
  const hw = {gpus:boards,launch_gpu_indices:[]};
  assert(gpuTools("linux",hw,false,{},true).showUnlock);
  assert.equal(gpuTools("linux",hw,false,{installed_pending_reboot:true}).unlockLabel,"已安装，未加载");
  assert.equal(gpuTools("linux",hw,false,{active:true}).unlockLabel,"模块已加载");
});
