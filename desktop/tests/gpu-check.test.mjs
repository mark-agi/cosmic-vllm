import test from "node:test";
import assert from "node:assert/strict";
import { sameCheckedCards } from "../src/lib/gpuInventory.ts";

const cards = [{ name:"V100",index:0,gpu_uuid:"GPU-111" },{ name:"4070",index:1,gpu_uuid:"GPU-112" }];
const reply = { ok:true,gpu_count:2,free_vram_gib:22,selected_gpus:cards.map(g=>({...g,vram_free_gib:11,vram_total_gib:12})) };
test("A successful check covers exactly the ordered selection",() => {
  assert(sameCheckedCards(cards,"0,1",reply));
  assert(sameCheckedCards([...cards].reverse(),"1,0",{...reply,selected_gpus:[...reply.selected_gpus].reverse()}));
});
for (const [title, ids, patch] of [
  ["reordered", "1,0", {}],["deselected","0",{}],["empty","",{}],["duplicated","0,0",{}],
  ["missing card","0,1",{selected_gpus:reply.selected_gpus.slice(1)}],
  ["stale count","0,1",{gpu_count:3}],["no available memory","0,1",{free_vram_gib:0}],
  ["driver failure","0,1",{ok:false}],
  ...Object.entries({gpu_uuid:"GPU-why",name:"3090",vram_free_gib:0,vram_total_gib:3}).map(([k,v])=>
    ["changed "+k, "0,1", {selected_gpus:[{...reply.selected_gpus[0],[k]:v},reply.selected_gpus[1]]}]),
])test("Rejects result for "+title,()=>assert.equal(sameCheckedCards(cards,ids,{...reply,...patch}),false));
