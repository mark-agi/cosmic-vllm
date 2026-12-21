import assert from "node:assert/strict";
import test from "node:test";
import { trainingSelection, inTrainingGroup } from "../src/lib/trainingGroup.ts";

const options = ["vlm", "sft", "gspo", "grpo", "orpo", "dpo"].map((id, i) =>
  ({id, group:["vlm", "sft", "rl_online", "rl_online", "rl_offline", "rl_offline"][i]}));

for (const [tab, current, expected] of [
  ["rl_online", "sft", "grpo"], ["rl_offline", "grpo", "dpo"], ["sft", "dpo", "sft"],
  ["sft", "vlm", "vlm"], ["all", "orpo", "orpo"], ["rl_online", "gspo", "gspo"],
  ["rl_offline", "orpo", "orpo"], ["all", "unavailable", "sft"],
]) {
  test(`selecting ${tab} from ${current} makes the active algorithm visible`, () => {
    const next = trainingSelection(options, tab, current);
    assert.equal(next, expected);
    assert(inTrainingGroup(options, tab).some(opt => opt.id === next));
  });
}
test("a missing default never falls back to an unrelated family", () => {
  assert.equal(trainingSelection(options.slice(0, 3), "rl_online", "sft"), "gspo");
  assert.equal(trainingSelection(options.slice(0, 3), "rl_offline", "gspo"), undefined);
});
