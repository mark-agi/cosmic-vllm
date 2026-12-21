import type { FinetuneParadigmItem } from "../types";

export type TrainingGroup = "all" | "sft" | "rl_online" | "rl_offline";

export function inTrainingGroup(items: FinetuneParadigmItem[], group: TrainingGroup) {
  if (group === "all") return items;
  return items.filter(p => p.group === group || (group === "sft" && p.group === "vlm"));
}

export function trainingSelection(items: FinetuneParadigmItem[], group: TrainingGroup, selected: string) {
  const visible = inTrainingGroup(items, group);
  if (visible.some(item => item.id === selected)) return selected;
  const preferred = {all: "sft", sft: "sft", rl_online: "grpo", rl_offline: "dpo"}[group];
  return visible.find(item => item.id === preferred)?.id ?? visible[0]?.id;
}
