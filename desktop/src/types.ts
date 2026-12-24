export type AppEdition = "windows" | "linux" | "macos";

export type NavTab =
  | "chat"
  | "media"
  | "developer"
  | "models"
  | "discover"
  | "calculator"
  | "plugins"
  | "finetune"
  | "profile";

export type PerformanceModeId = "max_speed" | "balanced" | "memory_tier" | "hyper_speed";

export interface GpuIdentity {
  index?: number;
  name: string;
  pci_bus_id?: string;
  pci_device_id?: string;
  device_hex?: string;
  gpu_uuid?: string;
  compute_available?: boolean;
  driver_version?: string;
}

export interface GpuInfo extends GpuIdentity {
  index: number;
  name: string;
  driver_version: string;
  pci_device_id: string;
  device_hex: string;
  vram_used_mib: number;
  vram_total_mib: number;
  vram_free_mib: number;
  utilization_pct: number;
  temperature_c: number;
  sm_clock_mhz?: number | null;
  thermal_slowdown?: boolean | null;
  sw_power_cap?: boolean | null;
  power_draw_w: number;
  power_limit_w: number;
  pcie_gen: number;
  pcie_width: number;
  gpu_unlock_supported: boolean;
  gpu_unlock_family: string | null;
  gpu_unlock_status: string;
  volta_revive_supported?: boolean;
  hyper_core_supported?: boolean;
  hyper_core_target?: string | null;
  unified_memory?: boolean;
  vendor?: string;
}

export interface HardwareSnapshot {
  hostname: string;
  os: string;
  os_release: string;
  arch: string;
  is_apple_silicon?: boolean;
  has_volta_gpu?: boolean;
  volta_driver_ok?: boolean;
  hyper_core_target?: string | null;
  cpu_model?: string;
  cpu_count: number;
  cpu_usage_pct?: number;
  cuda_version: string | null;
  driver_version: string | null;
  driver_installed?: boolean;
  driver_mode?: string | null;
  gpu_inventory_complete?: boolean;
  gpu_driver_degraded?: boolean;
  nvidia_kernel_flavor?: "open" | "proprietary" | null;
  gpu_count?: number;
  compute_gpu_count?: number;
  gpus: GpuInfo[];
  launch_gpu_indices?: number[];
  unavailable_gpus?: (GpuIdentity & { index: number; reason?: string })[];
  bare_gpus?: (GpuIdentity & { index: number; gpu_unlock_supported?: boolean })[];
  total_vram_gib: number;
  free_vram_gib: number;
  used_vram_gib: number;
  ram: {
    total_gib: number;
    available_gib: number;
    used_gib: number;
    used_pct: number;
    commit_total_gib: number;
    commit_avail_gib: number;
  };
  unified_budget_gib: number;
  disks: {
    mount: string;
    path: string;
    total_gib: number;
    free_gib: number;
    used_gib: number;
    used_pct: number;
  }[];
  timestamp: number;
}

export interface FitInfo {
  fit: string;
  badge: string;
  recommended_mode: PerformanceModeId;
  recommended_engine: string;
}

export interface LocalModel {
  id: string;
  name: string;
  vendor?: string;
  avatar_url?: string;
  repo_id?: string;
  path: string;
  display_path?: string;
  folder?: string;
  format: "gguf" | "safetensors" | "mlx" | "ninfer";
  quant: string;
  params: string;
  is_moe: boolean;
  architecture?: string;
  block_count?: number | null;
  expert_count?: number | null;
  expert_used_count?: number | null;
  kv_heads?: number | null;
  is_hybrid_ssm?: boolean;
  max_context?: number;
  size_bytes: number;
  size_gib: number;
  shards: number;
  complete_shards?: boolean;
  has_mtp: boolean;
  compatible_engines: string[];
  fit: FitInfo;
}

export interface EngineCustomConfig {
  single_user?: boolean;
  // Cosmic standard engine
  n_gpu_layers?: number;
  n_cpu_moe?: number | string;
  ctx_size?: number;
  kv_cache_type?: string;
  batch_size?: number;
  ubatch_size?: number;
  parallel?: number;
  threads?: number;
  // Concurrent server engine
  dtype?: string;
  gpu_memory_utilization?: number;
  max_model_len?: number;
  tensor_parallel_size?: number;
  pipeline_parallel_size?: number;
  kv_cache_dtype?: string;
  enforce_eager?: boolean;
  // shared
  extra_args?: string;
}

export interface ModeSpeedEstimate {
  backend_driver?: string | null;
  available?: boolean;
  launch_error?: string;
  engine_id: string;
  engine_label: string;
  estimated_tps_low?: number;
  estimated_tps_high?: number;
  estimated_tps_mid: number;
  estimated_tps_range: string;
  speed_note: string;
  vram_est_gib: number;
  ram_est_gib: number;
  n_cpu_moe?: number | null;
  kv_type?: string;
  offload_mode: string;
}

export interface HardwareSpeedMatrix {
  gpu_name: string;
  gpu_count: number;
  total_vram_gib: number;
  total_ram_gib: number;
  model_name: string;
  model_size_gib: number;
  context_length: number;
  modes: Record<string, ModeSpeedEstimate>;
}

export interface BenchmarkResult {
  ok: boolean;
  gpu_name: string;
  model: string;
  engine_id: string;
  engine_label: string;
  context_length: number;
  tps_source: "engine" | "end_to_end";
  gpu_indices: number[];
  tps: number;
  ttft_ms: number;
  completion_tokens: number;
  elapsed_s: number;
  measured_at: number;
}

export interface BenchmarkSuiteRow {
  engine_id: string;
  display_name: string;
  status: string;
  error?: string;
  load_time_s?: number;
  ttft_ms?: number;
  ttft_p95_ms?: number;
  decode_tps?: number;
  e2e_tps?: number;
  peak_vram_mib?: number;
  resident_ram_mib?: number;
  speedup_vs_standard_pct?: number | null;
  speedup_vs_lmstudio_pct?: number | null;
  speedup_vs_vllm_pct?: number | null;
  target_300_tps_met?: boolean;
}

export interface BenchmarkSuiteResult {
  timestamp: string;
  model_id: string;
  model_name: string;
  gpu_ids: string;
  context_length: number;
  max_tokens: number;
  warmup_runs: number;
  prompt_count: number;
  best_cosmic_engine: string | null;
  best_cosmic_display_name?: string | null;
  best_decode_tps: number;
  target_300_tps_met: boolean;
  avg_speedup_vs_standard_pct: number | null;
  results: BenchmarkSuiteRow[];
  output_path?: string;
}

export interface LoadPlanPreview {
  recommended_engine?: string | null;
  kv_managed_by_engine?: boolean;
  backend_driver?: string | null;
  manual_layer_limit?: boolean;
  available?: boolean;
  launch_error?: string;
  engine_id: string;
  engine_label?: string;
  supports_custom_config?: boolean;
  offload_mode: string;
  gpu_blocked?: boolean;
  heterogeneous_gpus?: boolean;
  tensor_split?: string;
  max_memory?: Record<string, string>;
  is_moe: boolean;
  is_hybrid_ssm?: boolean;
  block_count: number;
  expert_count: number;
  n_gpu_layers: number;
  n_cpu_moe: number | null;
  all_cpu_moe: boolean;
  kv_type: string;
  kv_gib: number;
  batch_size: number;
  ubatch_size: number;
  parallel_slots: number;
  threads: number;
  context_length: number;
  is_max_context?: boolean;
  native_max_context?: number;
  context_label?: string;
  gpu_name?: string;
  estimated_tps_low?: number;
  estimated_tps_high?: number;
  estimated_tps_mid?: number;
  estimated_tps_range?: string;
  speed_note?: string;
  gpu_bandwidth_gbs?: number;
  mode_estimates?: Record<string, ModeSpeedEstimate>;
  vram_est_gib: number;
  ram_est_gib: number;
  usable_vram_gib: number;
  free_vram_gib: number;
  total_vram_gib: number;
  free_ram_gib: number;
  total_ram_gib: number;
  summary: string;
  warning: string;
}

export interface EngineInstallState {
  engine_id: string;
  status: "idle" | "installing" | "completed" | "failed";
  progress: number;
  message: string;
  logs: string[];
  updated_at?: number;
  started_at?: number;
}

export interface EngineInfo {
  id: string;
  group?: "tier" | "baseline" | "hardware_plugin";
  name: string;
  role: string;
  description: string;
  available: boolean;
  available_on_edition?: boolean;
  bundled?: boolean;
  linux_exclusive?: boolean;
  runtime_tier?: "dedicated" | "native_builtin" | "not_installed";
  status_label?: string;
  installable?: boolean;
  update?: {
    installed_version?: string | null;
    target_version?: string | null;
    managed: boolean;
    update_available: boolean;
    message?: string;
  };
  install_state?: EngineInstallState | null;
  binary: string | null;
  version: string | null;
  formats: string[];
  supports_anthropic: boolean;
  supports_moe_offload: boolean;
  supports_speculative: boolean;
  turboquant_ready?: boolean;
  min_driver: string;
  platforms: string[];
}

export interface PerformanceMode {
  id: PerformanceModeId;
  name: string;
  en_name: string;
  target_tps: string;
  tagline: string;
  preferred_engines: string[];
  defaults: { context_length: number; kv_cache: string; speculative: boolean };
}

export interface RuntimeSlot {
  slot_id: string;
  is_primary: boolean;
  status: "loading" | "ready" | "error";
  error: string;
  error_tail?: string[];
  verified_ready?: boolean;
  vram_allocated_gib?: number;
  engine_id: string | null;
  engine_label?: string | null;
  mode: PerformanceModeId;
  port?: number;
  gpu_ids?: string;
  backend_url: string | null;
  supports_anthropic_native: boolean;
  model: LocalModel | null;
  served_model_id: string | null;
  context_length?: number | null;
  options?: Record<string, unknown>;
  plan_summary?: string;
  plan_warning?: string;
  load_progress_pct?: number;
  load_stage?: string;
  loaded_gib?: number;
  target_gib?: number;
  load_elapsed_s?: number | null;
  load_remaining_s?: number | null;
  load_timeout_remaining_s?: number | null;
  load_eta_source?: "history" | "cold" | "transfer" | "jit" | "experts" | "compile" | "warmup" | "overdue" | "unknown" | "beyond_timeout";
  backend_name?: string | null;
  started_at: number | null;
  ready_at: number | null;
  load_seconds: number | null;
}

export interface QuickChoice {
  choice_id: string;
  mode: PerformanceModeId;
  label: string;
  note: string;
  model_id: string;
  name: string;
  size_gib: number;
  params: string;
  context_length: number;
  device: string;
  placement: string;
  gpu_ids: string;
  single_user: boolean;
  cpu: boolean;
  compatibility?: boolean;
  runtime_label?: string;
}

export interface RuntimeStatus {
  slot_id?: string | null;
  status: "idle" | "loading" | "ready" | "error";
  error: string;
  error_tail?: string[];
  verified_ready?: boolean;
  vram_allocated_gib?: number;
  engine_id: string | null;
  engine_label?: string | null;
  mode: PerformanceModeId;
  backend_url: string | null;
  supports_anthropic_native: boolean;
  model: LocalModel | null;
  served_model_id: string | null;
  context_length?: number | null;
  options: Record<string, unknown>;
  plan_summary?: string;
  plan_warning?: string;
  load_progress_pct?: number;
  load_stage?: string;
  loaded_gib?: number;
  target_gib?: number;
  load_elapsed_s?: number | null;
  load_remaining_s?: number | null;
  load_timeout_remaining_s?: number | null;
  load_eta_source?: "history" | "cold" | "transfer" | "jit" | "experts" | "compile" | "warmup" | "overdue" | "unknown" | "beyond_timeout";
  backend_name?: string | null;
  started_at: number | null;
  ready_at: number | null;
  load_seconds: number | null;
  slots?: RuntimeSlot[];
  active_count?: number;
  ready_count?: number;
}

export type HubSortKey = "default" | "newest" | "downloads" | "likes";
export type HubSizeTier = "all" | "tiny" | "small" | "medium" | "large" | "xlarge";
export type HubFormatFilter = "all" | "gguf" | "apple" | "moe";
export type HubVendorFilter = "all" | "qwen" | "deepseek" | "llama" | "gemma" | "glm" | "minimax" | "mistral";

export interface HubModelItem {
  repo_id: string;
  owner: string;
  name: string;
  vendor?: string;
  avatar_url?: string;
  org_name?: string;
  chinese_name: string;
  description: string;
  downloads: number;
  stars: number;
  license: string;
  tags: string[];
  updated_at: number | string;
  source: "modelscope" | "github" | "huggingface";
  is_moe: boolean;
  is_gguf: boolean;
  is_apple_native?: boolean;
  params_b?: number | null;
  params_label?: string;
  size_tier?: string;
  fit?: FitInfo | null;
  web_url: string;
}

export interface HubFileItem {
  path: string;
  name: string;
  size_bytes: number;
  sha256: string;
  quant: string;
  format: string;
  download_url: string;
  fit: FitInfo;
}

export interface FeaturedModel {
  id: string;
  title: string;
  vendor?: string;
  avatar_url?: string;
  source: "modelscope" | "github" | "huggingface";
  alt_modelscope_id: string;
  category: PerformanceModeId;
  params: string;
  recommended_file: string;
  size_bytes: number;
  is_moe: boolean;
  benchmark_note: string;
  recommended_engine: string;
  tags: string[];
  fit: FitInfo;
}

export interface DownloadTask {
  blocked_reason?: string;
  id: string;
  source: string;
  repo_id: string;
  filename: string;
  url: string;
  dest_path: string;
  group_id?: string;
  group_downloaded_bytes?: number;
  group_total_bytes?: number;
  group_progress_pct?: number;
  group_status?: string;
  status: "queued" | "downloading" | "verifying" | "completed" | "paused" | "cancelled" | "failed";
  total_bytes: number;
  downloaded_bytes: number;
  progress_pct: number;
  speed_bps: number;
  eta_seconds: number | null;
  error: string;
}

export interface DownloadShardInfo {
  id: string;
  filename: string;
  status: DownloadTask["status"];
  downloaded_bytes: number;
  total_bytes: number;
  error?: string;
}

export interface DownloadGroupSummary {
  group_id: string;
  source: string;
  repo_id: string;
  status: DownloadTask["status"];
  group_downloaded_bytes: number;
  group_total_bytes: number;
  progress_pct: number;
  total_files: number;
  completed_files: number;
  failed_files: number;
  downloading_files: number;
  failed_shard_ids: string[];
  shards: DownloadShardInfo[];
}

export interface AddonItem {
  check_plan_id?: string;
  diagnostic_ready?: boolean;
  setup_url?: string;
  setup_hint?: string;
  recommendation?: "recommended" | "experimental" | "";
  plan_id?: string;
  gpu_name?: string;

  id: string;
  name: string;
  category: string;
  installed: boolean;
  required?: boolean;
  builtin_ready?: boolean;
  can_install?: boolean;
  can_rollback?: boolean;
  available_on_edition: boolean;
  linux_only: boolean;
  requires_sudo?: boolean;
  summary: string;
  action_label: string;
  command: string;
  download_url: string;
}

export interface AddonTask {
  id: string;
  addon_id: string;
  title: string;
  status: "running" | "completed" | "failed";
  progress: number;
  message: string;
  logs: string[];
  reboot_required?: boolean;
  updated_at?: number;
}

export interface DriverCheckResult {
  ok: boolean;
  driver_installed: boolean;
  driver_version: string | null;
  cuda_version?: string | null;
  status?: string;
  can_install?: boolean;
  plan_id?: string;
  recommended_package?: string;
  recommended_version?: string;
  available_packages?: string[];
  changes?: string[];
  upgrade_suggested?: boolean;
  gpus?: GpuIdentity[];
  message?: string;
}

export interface AppleFinetuneLossPoint {
  iter: number;
  step?: number;
  train_loss: number | null;
  val_loss: number | null;
  reward?: number | null;
}

export interface FinetuneParadigmItem {
  id: string;
  group: "sft" | "vlm" | "rl_online" | "rl_offline" | string;
  label: string;
  short: string;
  desc: string;
}

export interface FinetuneRewardOption {
  id: string;
  label: string;
  desc: string;
}

export interface FinetuneJobInfo {
  paradigm: string;
  train_type: string;
  model_path: string;
  model_name: string;
  data_dir: string;
  output_dir: string;
  adapter_path: string;
  fused_path: string;
  current_step: number;
  total_steps: number;
  progress_pct: number;
  train_loss: number | null;
  eval_loss: number | null;
  reward: number | null;
  kl: number | null;
  history: { step: number; train_loss: number | null; val_loss: number | null; reward: number | null }[];
  started_at: number | null;
  finished_at: number | null;
  can_fuse: boolean;
}

export interface AppleFinetuneJob {
  paradigm?: string;
  model_path: string;
  model_name: string;
  data_dir: string;
  adapter_path: string;
  fused_path: string;
  fine_tune_type: string;
  current_iter: number;
  total_iters: number;
  progress_pct: number;
  train_loss: number | null;
  val_loss: number | null;
  reward?: number | null;
  loss_history: AppleFinetuneLossPoint[];
  started_at: number | null;
  finished_at: number | null;
  can_fuse: boolean;
}

export interface FinetunePreset {
  train_type?: string;
  distributed?: string;
  gpu_ids?: string;
  batch_size?: number;
  grad_accum?: number;
  lora_rank?: number;
  lora_alpha?: number;
  num_layers?: number;
  max_length?: number;
  max_seq_length?: number;
  learning_rate?: number;
  epochs?: number;
  max_steps?: number;
  iters?: number;
  num_generations?: number;
  beta?: number;
  max_completion_length?: number;
  grad_checkpoint?: boolean;
  precision?: string;
  note?: string;
}

export interface FinetuneStatus {
  backend?: "apple_mlx" | "cosmic_studio" | "webui";
  installed: boolean;
  installing: boolean;
  install_progress: number;
  running: boolean;
  webui_running?: boolean;
  fusing?: boolean;
  status: "idle" | "installing" | "starting" | "running" | "completed" | "fusing" | "error";
  port: number;
  url_path: string;
  error: string;
  venv_dir: string;
  work_dir: string;
  install_logs: string[];
  runtime_logs: string[];
  capabilities?: Record<string, boolean>;
  paradigms?: FinetuneParadigmItem[];
  reward_options?: FinetuneRewardOption[];
  default_custom_reward?: string;
  job?: FinetuneJobInfo;
  apple_job?: AppleFinetuneJob;
}

export interface V100CompatInfo {
  has_volta: boolean;
  compatible: boolean;
  status: string;
  recommended_series: string;
  warning: string;
  enforce_eager?: boolean;
  optimizations: string[];
}

export interface NvidiaDriverStatus {
  id: string;
  applicable: boolean;
  installed: boolean;
  ready: boolean;
  driver_version: string | null;
  driver_mode: string | null;
  gpu_count: number;
  compute_gpu_count: number;
  v100_compat: V100CompatInfo;
  status: string;
  status_label: string;
  download_url: string;
}

export interface CudaToolkitStatus {
  id: string;
  applicable: boolean;
  ready: boolean;
  runtime_ready: boolean;
  toolkit_installed: boolean;
  nvcc_path: string | null;
  nvcc_version: string | null;
  cuda_path: string | null;
  preferred_cuda_path?: string;
  preferred_cuda_version?: string;
  driver_max_cuda: string | null;
  bundled_cudart: { source: string; path: string; name: string; version: string }[];
  available_installations: { path: string; nvcc: string; version: string }[];
  active_version: string | null;
  status: string;
  status_label: string;
  message: string;
  warnings: string[];
}

export interface CosmicHyperProbe {
  id: string;
  installed: boolean;
  verified: boolean;
  supported: boolean;
  target_family: string | null;
  binary: string | null;
  missing_tools?: string[];
  error: string;
  message: string;
}

export interface GpuProcessItem {
  pid: number;
  name: string;
  cmdline: string;
  category: string;
  vram_mib: number;
  ram_mib: number;
  cpu_pct: number;
  gpu_uuids: string[];
  protected: boolean;
  killable: boolean;
  slot_id?: string | null;
}

export interface InstalledRuntimeItem {
  id: string;
  name: string;
  installed: boolean;
  managed: boolean;
  paths: string[];
  binary: string | null;
  size_mb: number;
}

export interface SystemProcessesPayload {
  processes: GpuProcessItem[];
  count: number;
  killable_count: number;
  total_vram_mib: number;
  runtimes: InstalledRuntimeItem[];
  timestamp: number;
}

export interface ClearVramResult {
  ok: boolean;
  killed_pids: number[];
  killed_processes: { pid: number; name: string; vram_mib: number; category: string }[];
  skipped_pids: number[];
  freed_vram_mib: number;
  remaining_processes: GpuProcessItem[];
  message: string;
}

export interface UninstallRuntimeResult {
  ok: boolean;
  target: string;
  removed_paths: string[];
  freed_disk_mb: number;
  killed_pids: number[];
  errors: string[];
  runtimes: InstalledRuntimeItem[];
  message: string;
}

export interface MultiGpuTestResult {
  ok: boolean;
  heterogeneous: boolean;
  has_volta?: boolean;
  gpu_count: number;
  total_vram_gib: number;
  free_vram_gib: number;
  selected_gpus: { index: number; name: string; vram_total_gib: number; vram_free_gib: number; gpu_uuid: string; volta?: boolean }[];
  cuda_visible_devices: string;
  tensor_split: string;
  tensor_split_ratios?: number[];
  tensor_split_percent?: number[];
  max_memory: Record<string, string>;
  recommended_strategy: string;
  checks: { name: string; ok: boolean; detail: string }[];
  warnings: string[];
  summary: string;
}

export interface MachineScanResult {
  ok: boolean;
  models: LocalModel[];
  count: number;
  newly_discovered: number;
  scanned_dirs: number;
  discovered_dirs: string[];
  model_dirs: string[];
  elapsed_ms: number;
  timed_out: boolean;
  index_path: string;
  message: string;
}

export interface EnvActionResult {
  ok: boolean;
  target: string;
  action: string;
  message: string;
  open_url?: string;
  command?: string;
  manual_required?: boolean;
  needs_sudo_password?: boolean;
  driver_report?: DriverCheckResult;
  cuda_env?: CudaToolkitStatus;
  task?: AddonTask;
}

export interface CompanionToolItem {
  id: string;
  name: string;
  category: "ai_app" | "ops_tool" | string;
  installed: boolean;
  version?: string | null;
  binary?: string | null;
  status_label?: string;
  install_method?: string;
  platform_supported?: boolean;
  legacy_alias?: boolean;
  service_active?: boolean;
  persistence_mode_enabled?: boolean | null;
  summary: string;
  action_label: string;
  download_url: string;
  can_auto_install?: boolean;
}

export interface PluginsPayload {
  tasks?: AddonTask[];
  edition?: AppEdition;
  doctor: {
    overall: string;
    driver_download_url: string;
    recommended_driver: string;
    checks: { id: string; title: string; status: string; value: string; action: string | null }[];
  };
  nvidia_driver?: NvidiaDriverStatus;
  cuda_toolkit?: CudaToolkitStatus;
  v100_optimizer?: V100CompatInfo;
  cosmic_hyper_probe?: CosmicHyperProbe;
  tailscale: {
    installed: boolean;
    connected: boolean;
    ip: string | null;
    hostname?: string | null;
    dns_name?: string | null;
    peer_count?: number;
    online_peers?: number;
    openai_url?: string | null;
    anthropic_url?: string | null;
    note: string;
  };
  gpu_unlock: {
    repo: string;
    platform: string;
    platform_supported: boolean;
    hardware_supported: boolean;
    installed_pending_reboot?: boolean;
    active: boolean;
    gpu_name: string;
    pci_device_id: string | null;
    gpu_family: string | null;
    support_tier: string;
    expected_gains: Record<string, string>;
    linux_install_commands: string[];
    linux_rollback_commands: string[];
    note: string;
  };
  addons: AddonItem[];
  companion_tools?: CompanionToolItem[];
  pending_required_count?: number;
  pending_required_items?: { id: string; name: string; reason: string }[];
  turboquant: {
    installed: boolean;
    enabled: boolean;
    active_preset: string;
    calc_default: {
      layers: number;
      kv_heads: number;
      head_dim: number;
      context_tokens: number;
      fp16_gib: number;
      presets: { id: string; label: string; ratio: number; gib: number; cosine: number; calibration: boolean }[];
    };
    note: string;
  };
  speculative: {
    enabled: boolean;
    method: string;
    note: string;
  };
}

export interface TunnelStatus {
  enabled: boolean;
  connected: boolean;
  status: string;
  tunnel_id: string;
  dashboard_url: string;
  api_url: string;
  anthropic_url: string;
  lan_ips: string[];
  lan_dashboard_url: string;
  lan_api_url: string;
  local_dashboard_url: string;
  local_api_url: string;
  api_key: string;
  relay_origin: string;
  error: string;
  connected_at: number | null;
  requests_proxied: number;
}

export interface OwnerChannelStatus {
  disconnecting?: boolean;
  disconnect_unconfirmed?: boolean;
  enabled: boolean;
  ready: boolean;
  online: boolean;
  label: string;
  url: string;
  reason: string;
}

export interface BoundAccountPublic {
  username: string;
  display_name: string;
  masked_identifier: string;
  site: "global" | "cn";
  site_label: string;
}

export interface CosmicAccountStatus {
  logged_in: boolean;
  is_remote?: boolean;
  remote_unlocked?: boolean;
  dashboard_auth?: "pin" | "password";
  dashboard_pin?: string;
  device_id: string;
  account: {
    logged_in?: boolean;
    auth_method?: string;
    site?: "global" | "cn";
    origin?: string;
    account_id?: string;
    username?: string;
    display_name?: string;
    avatar_url?: string;
    local_avatar_url?: string;
    email?: string;
    token_verified?: boolean;
    channel_bound?: boolean;
    channel_synced_at?: number;
  };
}

export interface GateInfo {
  logged_in: boolean;
  is_remote?: boolean;
  remote_unlocked?: boolean;
  dashboard_auth?: "pin" | "password";
  bound_account?: BoundAccountPublic | null;
  version: string;
  edition: AppEdition;
  hostname: string;
  gpu_name: string;
  gpu_count: number;
  total_vram_gib: number;
  ram_total_gib: number;
  tunnel_connected: boolean;
  default_site?: "global" | "cn";
}

export interface LocalUsageModelStat {
  model: string;
  params_b: number;
  tier_id: string;
  tier_label: string;
  usd_per_1m: number;
  cny_per_1m: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  requests: number;
  saved_cny: number;
  last_used_at: number;
}

export interface ApiPriceTier {
  id: string;
  label: string;
  max_b: number;
  usd_per_1m: number;
  cny_per_1m: number;
  examples: string;
}

export interface LocalUsageSummary {
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  total_requests: number;
  estimated_saved_cny: number;
  estimated_saved_cny_precise: number;
  estimated_saved_usd: number;
  hardware_cost_cny: number;
  hardware_cost_is_custom: boolean;
  payback_pct: number;
  remaining_cny: number;
  effective_cny_per_1m: number;
  remaining_tokens_million: number;
  payback_total_tokens_million: number;
  models: LocalUsageModelStat[];
  price_tiers: ApiPriceTier[];
  updated_at: number;
  last_cloud_sync_at: number;
}

export interface CosmicProfilePayload {
  site: "global" | "cn";
  site_label: string;
  origin: string;
  wallet_url: string;
  currency: string;
  currency_code?: string;
  usd_exchange_rate?: number;
  quota_per_unit: number;
  account_id: string;
  username: string;
  display_name: string;
  email: string;
  phone: string;
  group: string;
  avatar_url: string;
  local_avatar_url: string;
  auth_method: string;
  balance_live: boolean;
  needs_reauth?: boolean;
  quota: number | null;
  used_quota: number | null;
  balance_amount: number | null;
  used_amount: number | null;
  cloud_request_count?: number;
  cloud_total_tokens?: number;
  cloud_local_vllm_tokens?: number;
  cloud_local_vllm_saved_cny?: number;
  combined_total_tokens?: number;
  local_usage?: LocalUsageSummary | null;
  subscription: {
    active: boolean;
    plan_name: string;
    expires_at?: string | number;
    remaining_quota?: number | string | null;
    raw_status?: string;
  } | null;
  sync_note: string;
  channel_bound: boolean;
  channel_label?: string;
  tunnel_connected: boolean;
  tunnel_dashboard_url: string;
  device_id: string;
}

export interface CalcContextTierEntry {
  ctx_k: number;
  decode_tps: number;
  status: "ready" | "playable" | "slow" | "insufficient";
}

export interface HardwareCalcModelRow {
  id: string;
  name: string;
  example: string;
  repo_id?: string;
  params_b: number;
  active_b: number;
  size_gib: number;
  is_moe: boolean;
  native_max_ctx_k?: number;
  applied_ctx_k?: number;
  status: "ready" | "playable" | "slow" | "insufficient";
  tier_label: string;
  mode_label: string;
  decode_tps: number;
  prefill_tps: number;
  max_concurrency: number;
  requested_concurrency: number;
  concurrent_per_user_tps: number;
  total_concurrent_tps: number;
  max_context_k: number;
  context_tiers?: {
    min: CalcContextTierEntry;
    mid: CalcContextTierEntry;
    max: CalcContextTierEntry;
  };
  kv_cache_gib?: number;
  kv_active_total_gib?: number;
  vram_hit_pct: number;
  unlock_applied?: boolean;
  load_seconds: number;
  reference_bytes?: number | null;
  weight_source?: "file" | "estimate" | "manual";
  fits_storage?: boolean;
  fits_concurrency?: boolean;
  storage_note: string;
}

export interface CustomCalcModelResult {
  params_b: number;
  active_b: number;
  is_moe: boolean;
  size_gib: number;
  native_max_ctx_k: number;
  applied_ctx_k: number;
  status: "ready" | "playable" | "slow" | "insufficient";
  tier_label: string;
  mode_label: string;
  decode_tps: number;
  prefill_tps: number;
  max_concurrency: number;
  requested_concurrency: number;
  concurrent_per_user_tps: number;
  total_concurrent_tps: number;
  max_context_k: number;
  kv_cache_gib: number;
  vram_hit_pct: number;
  load_seconds: number;
  weight_source?: "file" | "estimate" | "manual";
  fits_storage?: boolean;
  fits_concurrency?: boolean;
  storage_note: string;
  shortfall_gib: number;
  verdict: string;
  context_tiers: {
    min: CalcContextTierEntry;
    mid: CalcContextTierEntry;
    max: CalcContextTierEntry;
  };
}

export interface HardwareCalcPayload {
  inputs: {
    gpu_model: string;
    gpu_name: string;
    gpu_note?: string;
    gpu_count: number;
    total_vram_gib: number;
    ram_gb: number;
    pcie_gen: number;
    ram_gen: "ddr4" | "ddr5";
    ram_channels: number;
    ssd_gb: number;
    hdd_gb: number;
    quant_level: "q2" | "q4" | "q8" | "fp16";
    concurrency: number;
    context_k: number;
    context_tier?: "min" | "mid" | "max" | "custom";
    linux_gpu_unlock: boolean;
    gpu_supports_unlock: boolean;
    arch_filter?: "all" | "dense" | "moe";
    inference_mode?: "auto" | "cosmic_turbo" | "cosmic_compress" | "cosmic_hyper" | "cosmic_universe" | "standard" | "vllm";
    custom_params_b?: number | null;
    custom_weight_gib?: number | null;
    extra_gpus?: {gpu_model: string; gpu_count: number}[];
    custom_is_moe?: boolean;
    custom_active_b?: number | null;
  };
  summary: {
    unified_pool_gib: number;
    max_deployable_b: number;
    max_vram_only_b?: number;
    max_pool_b?: number;
    peak_tps: number;
    peak_total_tps: number;
    vram_bw_gbs: number;
    ram_bw_gbs: number;
    ram_eff_gbs?: number;
    pcie_bw_gbs: number;
    pcie_eff_gbs?: number;
    mode_note?: string;
    pcie_effect_note?: string;
    unlock_effect_note?: string;
  };
  custom_model?: CustomCalcModelResult | null;
  models: HardwareCalcModelRow[];
  catalog: {
    gpus: { id: string; name: string; group: string; vram_gib: number; bw_gbs: number; gpu_unlock: boolean; unified_memory?: boolean; note?: string }[];
    quants: { id: string; label: string }[];
    modes?: { id: string; label: string; short: string; note: string }[];
  };
}

export interface GatewayLogEntry {
  id: string;
  ts: number;
  source?: string;
  path: string;
  engine: string;
  model: string;
  status: number;
  latency_ms: number;
  ttft_ms?: number | null;
  completion_tokens?: number;
  tps?: number;
  chunks?: number;
  stream: boolean;
  error?: string;
}

export interface ActiveGatewayTask {
  id: string;
  source: string;
  path: string;
  model: string;
  engine: string;
  stream: boolean;
  messages: number;
  status: "prefill" | "generating" | string;
  started_at: number;
  elapsed_ms: number;
  ttft_ms: number | null;
  tokens: number;
  tps: number;
  error: string;
}

export interface GatewayLivePayload {
  active_tasks: ActiveGatewayTask[];
  recent_logs: GatewayLogEntry[];
  stats: {
    active_count: number;
    total_requests: number;
    avg_tps: number;
    error_count: number;
  };
  runtime: RuntimeStatus;
  hardware: {
    gpus: GpuInfo[];
    ram: HardwareSnapshot["ram"];
    total_vram_gib: number;
  };
}

export interface GatewayApiKeyItem {
  id: string;
  name: string;
  key: string;
  created_at: number;
}

export interface ChatAttachment {
  id: string;
  name: string;
  kind: "image" | "file";
  mime: string;
  sizeBytes: number;
  dataUrl?: string;
  extractedText?: string;
  charCount?: number;
  truncated?: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  attachments?: ChatAttachment[];
  reasoning?: string;
  tokens?: number;
  tps?: number;
  ttftMs?: number;
  failure?: string;
  metricsSource?: "engine";
  engine?: string;
  ts: number;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updatedAt: number;
}

export interface AppUpdateCheckResult {
  ok: boolean;
  current_version: string;
  latest_version: string;
  has_update: boolean;
  manual_update?: {
    version: string;
    url: string;
    filename: string;
    sha256: string;
    publisher_signature: string;
    notarized: boolean;
  } | null;
  edition: AppEdition;
  release_notes: string;
  published_at: string;
  download_url: string;
  mirrors?: string[];
  kind?: string;
  filename: string;
  sha256: string;
  checked_at: number;
  offline?: boolean;
  message: string;
}

export interface AppUpdateStatus {
  status: "idle" | "downloading" | "ready" | "error";
  version: string;
  progress: number;
  downloaded_bytes: number;
  total_bytes: number;
  speed_bps: number;
  file_path: string;
  filename: string;
  sha256_verified: boolean;
  sha256?: string;
  error: string;
}

export interface ChatFileExtractResult {
  ok: boolean;
  filename: string;
  kind: "pdf" | "docx" | "text" | string;
  size_bytes: number;
  char_count: number;
  truncated: boolean;
  text: string;
}

export interface MediaEngineItem {
  id: "image" | "video" | "speech" | "digital_human";
  name: string;
  subtitle: string;
  capabilities: string[];
  api_endpoints: string[];
  min_vram_gib: number;
  min_mac_ram_gib: number;
  installed: boolean;
  installing: boolean;
  progress: number;
  message: string;
  error: string;
  logs: string[];
  venv_dir: string;
}

export interface MediaModelItem {
  id: string;
  engine_id: "image" | "video" | "speech" | "digital_human";
  capability: "image" | "tts" | "asr" | "video" | "digital_human";
  modality?: "image" | "video" | "speech" | "digital_human";
  name: string;
  vendor: string;
  size_gib: number;
  min_vram_gib: number;
  min_mac_ram_gib: number;
  license: string;
  tags: string[];
  summary: string;
  modes?: string[];
  default_size?: string;
  downloaded: boolean;
  downloading: boolean;
  download_progress: number;
  download_error: string;
  local_path: string;
  fit: "ready" | "tight" | "heavy";
  fit_note: string;
}

export interface MediaVoiceItem {
  id: string;
  name: string;
  lang: string;
  gender: string;
  kind: "builtin" | "cloned";
  ref_text?: string;
  size_bytes?: number;
  created_at?: number;
}

export interface MediaAvatarItem {
  id: string;
  name: string;
  media_kind: "image" | "video";
  default_voice: string;
  size_bytes: number;
  created_at: number;
}

export interface MediaTaskItem {
  id: string;
  object: string;
  kind: "image" | "video" | "digital_human";
  mode?: string;
  model: string;
  model_name: string;
  prompt: string;
  size: string;
  seconds: number;
  status: "queued" | "in_progress" | "completed" | "failed";
  progress: number;
  stage: string;
  error: string;
  created_at: number;
  finished_at: number | null;
  size_bytes: number;
  content_url: string;
  logs: string[];
}

export interface MediaStudioStatus {
  edition: AppEdition;
  is_apple_silicon: boolean;
  ffmpeg_ready: boolean;
  ffmpeg_path: string;
  engines: MediaEngineItem[];
  models: MediaModelItem[];
  voices: MediaVoiceItem[];
  avatars: MediaAvatarItem[];
  tasks: MediaTaskItem[];
}
