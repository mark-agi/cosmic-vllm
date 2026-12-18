import test from "node:test";
import assert from "node:assert/strict";
import { calculatorCards } from "../src/lib/calculatorHardware.ts";

const card = (name, gib) => ({name, vram_total_mib: gib * 1024});
test("calculator keeps real mixed card groups and VRAM variants", () => {
  const {primary, extra, skipped} = calculatorCards([
    card("Tesla V100-PCIE-32GB",32), card("GeForce RTX 4070",12),
    card("Tesla V100-SXM2-16GB",16),card("GeForce RTX 4070",12)
  ]);
  assert.deepEqual(primary,{gpu_model:"v100_32g",gpu_count:1});
  assert.deepEqual(extra,[{gpu_model:"rtx_4070_12g",gpu_count:2},{gpu_model:"v100_sxm2_16g",gpu_count:1}]);
  assert.deepEqual(skipped,[]);
});
test("unknown, mismatched and offline cards do not inflate capacity", () => {
  const result = calculatorCards([card("example",24), card("RTX 3080",12),
    {...card("RTX 3080",20), compute_available:false}, card("RTX 3080 Ti",12)]);
  assert.equal(result.primary,undefined);
  assert.equal(result.skipped.length,4);
});
