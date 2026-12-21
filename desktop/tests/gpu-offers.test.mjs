import test from "node:test";
import assert from "node:assert/strict";
import {hardwareOffer} from "../src/lib/gpuInventory.ts";
const v100 = {index:0,name:"Tesla V100",volta_revive_supported:true};
const rtx = {index:1,name:"RTX 3080",gpu_unlock_supported:true,gpu_unlock_status:"Stable"};
const newer = {index:2,name:"RTX 4070",gpu_unlock_supported:true,gpu_unlock_status:"Experimental"};
const vf={id:"volta_revive",recommendation:"recommended",gpu_name:v100.name,available_on_edition:true,can_install:true,plan_id:"approved"};
const gu={id:"gpu_unlock",recommendation:"recommended",gpu_name:rtx.name,available_on_edition:true};
const linux={gpus:[v100,rtx],driver_version:"580.200",nvidia_kernel_flavor:"proprietary",gpu_inventory_complete:true};
const open={...linux,gpus:[rtx],nvidia_kernel_flavor:"open"};
test("V100 requires the confirmed, installed driver and a current plan",()=>{
  assert.equal(hardwareOffer("linux",linux,[gu,vf]),vf);
  for (const change of [{gpus:[rtx]}, {launch_gpu_indices:[1]}, {gpu_inventory_complete:false}, {unavailable_gpus:[rtx]}, {driver_version:"590"}, {nvidia_kernel_flavor:"open"}])
    assert.equal(hardwareOffer("linux",{...linux,...change},[vf,gu]),undefined);
  for (const change of [{plan_id:""}, {installed:true}, {can_install:false}, {recommendation:""}])
    assert.equal(hardwareOffer("linux",linux,[{...vf,...change}]),undefined);
});
test("reboot changes are never suggested for partial hosts or mixed support tiers",()=>{
  assert.equal(hardwareOffer("linux",open,[gu]),gu);
  assert.equal(hardwareOffer("linux",{...open,gpus:[rtx,newer]},[gu]),undefined);
  assert.equal(hardwareOffer("linux",{...open,gpus:[rtx,newer]},[{...gu,recommendation:"experimental"}])?.recommendation,"experimental");
  for(const change of [{launch_gpu_indices:[]},{bare_gpus:[rtx,newer]},{gpus:[v100,rtx]},{gpu_driver_degraded:true}])
    assert.equal(hardwareOffer("linux",{...open,...change},[gu]),undefined);
});
for (const os of ["macos","windows"])
  test(os + " cannot show either Linux recommendation",()=>{
    assert.equal(hardwareOffer(os,linux,[vf]),undefined);
    assert.equal(hardwareOffer(os,open,[gu]),undefined);
  });
