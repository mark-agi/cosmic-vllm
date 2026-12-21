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

for (const [chip, ram, key] of [
  ["M1",8,"apple_m1_8g"], ["M1",16,"apple_m1_16g"],
  ["M2",8,"apple_m2_8g"], ["M2",16,"apple_m2_16g"], ["M2",24,"apple_m2_24g"],
  ["M3",8,"apple_m3_8g"], ["M3",16,"apple_m3_16g"], ["M3",24,"apple_m3_24g"],
  ["M4",16,"apple_m4_16g"], ["M4",24,"apple_m4_24g"], ["M4",32,"apple_m4_32g"],
  ["M4 Pro",48,"apple_m4_pro_48g"], ["M4 Max",128,"apple_m4_max_128g"],
  ["M3 Ultra",256,"apple_m3_ultra_256g"],
]) {
  test("use physical unified memory, not wired budget - " + key, () => {
    const g = {...card("Apple " + chip + " (7核 Metal GPU)",ram * (ram > 36 ? 0.82 : 0.75)),unified_memory:true};
    const result = calculatorCards([g], ram);
    assert.deepEqual(result.primary,{gpu_model:key,gpu_count:1});
    assert.deepEqual(result.skipped,[]);
  });
}
test("no implicit Apple M1 or PC VRAM substitution",()=>{
  for(const name of ["Apple", "Apple M1 Pro", "Apple M2 Max", "Apple M5", "Apple M12", "Apple M4 Ultra"]) {
    assert.equal(calculatorCards([card(name,16)],16).primary,undefined);
  }
  assert.equal(calculatorCards([card("RTX 4070",12)],128).primary.gpu_model,"rtx_4070_12g");
  assert.equal(calculatorCards([card("Apple M1",6)],0).primary,undefined);
});
