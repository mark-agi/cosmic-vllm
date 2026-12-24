import type {
  DiagnosticConflictData,
  DiagnosticReportResult,
  DiagnosticSnapshot,
  DiagnosticTelemetrySnapshot,
  DiagnosticJob,
  GpuTest,
  Scope,
  Volume,
} from "./hardwareDiagnostics";
import type {
  AddonItem,
  AddonTask,
  AppEdition,
  AppUpdateCheckResult,
  AppUpdateStatus,
  BenchmarkResult,
  BenchmarkSuiteResult,
  ChatFileExtractResult,
  ClearVramResult,
  OwnerChannelStatus,
  CosmicAccountStatus,
  CosmicHyperProbe,
  CosmicProfilePayload,
  DownloadGroupSummary,
  DownloadTask,
  DriverCheckResult,
  EngineCustomConfig,
  EngineInfo,
  EngineInstallState,
  EnvActionResult,
  FeaturedModel,
  FinetunePreset,
  FinetuneStatus,
  GateInfo,
  GatewayApiKeyItem,
  GatewayLivePayload,
  GatewayLogEntry,
  HardwareCalcPayload,
  HardwareSnapshot,
  HardwareSpeedMatrix,
  HubFileItem,
  HubFormatFilter,
  HubModelItem,
  HubSizeTier,
  HubSortKey,
  HubVendorFilter,
  LoadPlanPreview,
  LocalModel,
  MachineScanResult,
  MultiGpuTestResult,
  PerformanceMode,
  PerformanceModeId,
  PluginsPayload,
  RuntimeStatus,
  SystemProcessesPayload,
  TunnelStatus,
  UninstallRuntimeResult,
} from "../types";

declare global {
  interface Window {
    cosmic?: {
      apiBase: string;
      platform: string;
      softwareUi?: boolean;
      systemLanguage?: string;
      openLogin?: (url: string, mode?: "window" | "external") => Promise<void>;
      closeLoginWindow?: () => Promise<void>;
      openExternal?: (url: string) => Promise<void>;
      setTheme?: (theme: "dark" | "light") => void;
      getDesktopPrefs?: () => Promise<{ closeToTray: boolean; autoStart: boolean; supported: boolean }>;
      setDesktopPrefs?: (patch: { closeToTray?: boolean; autoStart?: boolean }) => Promise<{ closeToTray: boolean; autoStart: boolean; supported: boolean }>;
      updateTrayStatus?: (info: { modelName?: string; status?: string; tunnelConnected?: boolean }) => void;
      hideToTray?: () => void;
      quitApp?: () => void;
      openUpdateInstaller?: (filePath: string) => Promise<{ ok: boolean; error?: string }>;
      onNavigate?: (cb: (payload: { tab: string; action?: string }) => void) => () => void;
      onPrefsChanged?: (cb: (prefs: { closeToTray: boolean; autoStart: boolean; supported: boolean }) => void) => () => void;
    };
    __COSMIC_BASE_PATH__?: string;
  }
}

export function getApiBase(): string {
  if (typeof window !== "undefined" && window.cosmic?.apiBase) {
    return window.cosmic.apiBase;
  }
  if (typeof window !== "undefined" && window.__COSMIC_BASE_PATH__) {
    return window.__COSMIC_BASE_PATH__;
  }
  if (typeof window !== "undefined" && window.location.protocol.startsWith("http")) {
    const m = /^(\/vllm-tunnel\/[a-z0-9]+)/i.exec(window.location.pathname);
    if (m) return m[1];
    return "";
  }
  return "http://127.0.0.1:1234";
}

export function hubAvatarProxyUrl(url?: string): string {
  if (!url || !url.startsWith("http")) return "";
  return `${getApiBase()}/api/hub/avatar?url=${encodeURIComponent(url)}`;
}

/** Canonical customer-facing mode & engine labels. */
export function formatRunMode(mode?: PerformanceModeId | null): string {
  switch (mode) {
    case "max_speed": return "速度模式";
    case "balanced": return "适中模式";
    case "memory_tier": return "压缩模式";
    case "hyper_speed": return "极致模式";
    default: return "本地推理";
  }
}

export function formatEngineLabel(engineId?: string | null, _edition?: AppEdition): string {
  if (!engineId) return "未加载";
  switch (engineId.toLowerCase()) {
    case "cosmic_turbo":
    case "cosmic_mlx":
      return "速度模式 · Cosmic 极速引擎";
    case "cosmic_compress":
      return "适中模式 · Cosmic 均衡引擎";
    case "cosmic_universe":
      return "压缩模式 · Cosmic 压缩引擎";
    case "cosmic_hyper":
      return "极致模式 · Cosmic 专核引擎";
    case "vllm":
      return "并发模式 · Cosmic 并发推理核";
    case "standard":
      return "兼容模式 · Cosmic 原生推理核";
    default:
      return engineId;
  }
}

const QUICK_TIMEOUT_PATH = /^\/api\/(?:account\/|health\b)/;

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const url = getApiBase() + path;
  const method = (init?.method || "GET").toUpperCase();
  const applyQuickTimeout = QUICK_TIMEOUT_PATH.test(path);
  let timeoutController: AbortController | null = null;
  let timeoutId: ReturnType<typeof setTimeout> | null = null;
  let timedOut = false;
  let onCallerAbort: (() => void) | null = null;

  if (applyQuickTimeout) {
    timeoutController = new AbortController();
    if (init?.signal) {
      if (init.signal.aborted) {
        timeoutController.abort(init.signal.reason);
      } else {
        onCallerAbort = () => timeoutController?.abort(init.signal?.reason);
        init.signal.addEventListener("abort", onCallerAbort, { once: true });
      }
    }
    timeoutId = setTimeout(() => {
      timedOut = true;
      timeoutController?.abort(new Error("请求超时"));
    }, 15_000);
  }

  const fetchInit: RequestInit = {
    ...init,
    signal: timeoutController ? timeoutController.signal : init?.signal,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  };
  let res: Response;
  try {
    try {
      res = await fetch(url, fetchInit);
    } catch (err) {
      if (timedOut) {
        throw Object.assign(new Error("连接服务超时，请检查网络或本地网关后重试"), { status: 504, reason: "timeout" });
      }
      if (init?.signal?.aborted) {
        throw err;
      }
      // Auto-retry once on transient socket reset / Failed to fetch for idempotent GET requests
      if (method === "GET" && !fetchInit.signal?.aborted) {
        await new Promise((r) => setTimeout(r, 350));
        try {
          res = await fetch(url, fetchInit);
        } catch {
          if (timedOut) {
            throw Object.assign(new Error("连接服务超时，请检查网络或本地网关后重试"), { status: 504, reason: "timeout" });
          }
          throw new Error("网络连接中断或服务响应超时，请稍后重试");
        }
      } else {
        throw new Error(err instanceof Error && err.message !== "Failed to fetch" ? err.message : "网络连接中断或服务响应超时，请稍后重试");
      }
    }
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      let reason: string | undefined;
      let code: string | undefined;
      let data: unknown;
      try {
        const err = await res.json();
        data = err;
        msg = err.detail || err.message || msg;
        if (typeof err.reason === "string") reason = err.reason;
        if (typeof err.code === "string") code = err.code;
      } catch {
        /* noop */
      }
      if (res.status === 401 && msg === "REMOTE_UNLOCK_REQUIRED" && typeof window !== "undefined") {
        window.dispatchEvent(new Event("cosmic:remote-expired"));
      }
      throw Object.assign(new Error(msg), { status: res.status, reason, code, data });
    }
    try {
      return await res.json() as T;
    } catch {
      throw new Error("本机服务没有返回有效数据，请重启奇点工厂后重试。");
    }
  } finally {
    if (timeoutId !== null) clearTimeout(timeoutId);
    if (init?.signal && onCallerAbort) {
      init.signal.removeEventListener("abort", onCallerAbort);
    }
  }
}

export const api = {
  dashboardSummary: (signal: AbortSignal, activity = false) =>
    req<import("./remoteDashboard").DashboardSummary>("/api/dashboard/summary", {
      signal, cache: "no-store", headers: activity ? { "x-cosmic-activity": "user" } : {},
    }),
  diagnosticStatus: (signal: AbortSignal) =>
    req<DiagnosticSnapshot>("/api/system/diagnostics", { signal, cache: "no-store" }),
  diagnosticLatest: (signal?: AbortSignal) =>
    req<{ available: boolean; telemetry: DiagnosticTelemetrySnapshot | null }>("/api/system/diagnostics/latest", {
      signal,
      cache: "no-store",
    }),
  diagnosticReport: (
    payload?: { job_id?: string; slot_id?: string; auto_load_model_id?: string },
    signal?: AbortSignal,
  ) =>
    req<DiagnosticReportResult>("/api/system/diagnostics/report", {
      method: "POST",
      signal,
      body: JSON.stringify(payload || {}),
    }),
  startDiagnostic: (
    scope: Scope,
    volume: Volume,
    signal: AbortSignal,
    opts?: {
      gpu_uuids?: string[];
      gpu_tool?: string;
      psu_duration_s?: number;
      gpu_burn_duration_s?: number;
      gpu_burn_isolated?: boolean;
      force_isolate?: boolean;
    },
  ) =>
    req<DiagnosticJob>("/api/system/diagnostics", {
      method: "POST",
      signal,
      body: JSON.stringify({
        scope,
        volume,
        ...(opts?.gpu_uuids && opts.gpu_uuids.length ? { gpu_uuids: opts.gpu_uuids } : {}),
        ...(opts?.gpu_tool ? { gpu_tool: opts.gpu_tool } : {}),
        ...(opts?.psu_duration_s ? { psu_duration_s: opts.psu_duration_s } : {}),
        ...(opts?.gpu_burn_duration_s !== undefined ? { gpu_burn_duration_s: opts.gpu_burn_duration_s } : {}),
        ...(opts?.gpu_burn_isolated !== undefined ? { gpu_burn_isolated: opts.gpu_burn_isolated } : {}),
        ...(opts?.force_isolate !== undefined ? { force_isolate: opts.force_isolate } : {}),
      }),
    }),
  startGpuDiagnostic: (
    scope: GpuTest,
    gpu_uuid: string,
    signal: AbortSignal,
    opts?: { gpu_burn_duration_s?: number; gpu_burn_isolated?: boolean; force_isolate?: boolean },
  ) =>
    req<DiagnosticJob>("/api/system/diagnostics/gpu", {
      method: "POST",
      signal,
      body: JSON.stringify({
        scope,
        gpu_uuid,
        confirmation: "run-single-gpu-load",
        ...(opts?.gpu_burn_duration_s !== undefined ? { gpu_burn_duration_s: opts.gpu_burn_duration_s } : {}),
        ...(opts?.gpu_burn_isolated !== undefined ? { gpu_burn_isolated: opts.gpu_burn_isolated } : {}),
        ...(opts?.force_isolate !== undefined ? { force_isolate: opts.force_isolate } : {}),
      }),
    }),
  stopDiagnostic: (jobId: string, signal: AbortSignal) =>
    req<DiagnosticJob>(`/api/system/diagnostics/${encodeURIComponent(jobId)}/stop`, { method: "POST", signal }),
  hardware: (force = false) => req<HardwareSnapshot>(force ? "/api/hardware?force=true" : "/api/hardware"),
  engines: (edition?: AppEdition) =>
    req<{ edition: AppEdition; engines: EngineInfo[]; modes: PerformanceMode[] }>(
      edition ? `/api/engines?edition=${edition}` : "/api/engines",
    ),
  enginesInstall: (engine_id: string) =>
    req<{ ok: boolean; already_running?: boolean; state?: EngineInstallState; message?: string }>(
      "/api/engines/install",
      { method: "POST", body: JSON.stringify({ engine_id }) },
    ),
  enginesInstallStatus: () => req<{ tasks: Record<string, EngineInstallState> }>("/api/engines/install-status"),
  library: () => req<{ models: LocalModel[]; model_dirs: string[]; count: number; index_path?: string }>("/api/library"),
  scanMachineModels: (extra_roots?: string[], max_seconds = 12) =>
    req<MachineScanResult>("/api/library/scan-machine", {
      method: "POST",
      body: JSON.stringify({ extra_roots, max_seconds }),
    }),
  addLibraryPath: (path: string) =>
    req<{ ok: boolean; models: LocalModel[]; model_dirs: string[]; count: number }>("/api/library/add-path", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  deleteModel: (id: string) => req<{ deleted: boolean }>(`/api/library/${encodeURIComponent(id)}`, { method: "DELETE" }),
  testMultiGpu: (gpu_ids?: string, engine = "standard") =>
    req<MultiGpuTestResult>("/api/hardware/test-multi-gpu", {
      method: "POST",
      body: JSON.stringify({ gpu_ids, engine }),
    }),
  systemProcesses: () => req<SystemProcessesPayload>("/api/system/processes"),
  clearVram: (pids?: number[], slot_id?: string) =>
    req<ClearVramResult>("/api/system/clear-vram", {
      method: "POST",
      body: JSON.stringify(pids ? { pids, slot_id } : {}),
    }),
  uninstallRuntime: (target = "all", kill_processes = true) =>
    req<UninstallRuntimeResult>("/api/system/uninstall-runtime", {
      method: "POST",
      body: JSON.stringify({ target, kill_processes }),
    }),
  envAction: (payload: {
    target: "nvidia_driver" | "cuda_toolkit";
    action: "install" | "switch" | "repair" | "uninstall";
    version?: string;
    cuda_path?: string;
    driver_plan?: string;
    sudo_password?: string;
    edition?: AppEdition;
  }) => req<EnvActionResult>("/api/system/env-action", { method: "POST", body: JSON.stringify(payload) }),
  verifyHyperCore: () => req<CosmicHyperProbe>("/api/plugins/hyper-core/verify", { method: "POST" }),
  runtimePresets: () => req<{ choices: import("../types").QuickChoice[]; hint?: string; retry_memory?: boolean }>("/api/runtime/presets"),
  startPreset: (choice_id: string, confirm_cpu: boolean) =>
    req<RuntimeStatus>("/api/runtime/start", { method: "POST", body: JSON.stringify({ choice_id, confirm_cpu }) }),
  runtimeStatus: () => req<RuntimeStatus>("/api/runtime/status"),
  runtimeLogs: (tail = 120, slotId?: string) =>
    req<{ lines: string[] }>(slotId ? `/api/runtime/logs?tail=${tail}&slot_id=${encodeURIComponent(slotId)}` : `/api/runtime/logs?tail=${tail}`),
  runtimePlan: (payload: {
    gpu_ids?: string;
    model_id: string;
    mode: PerformanceModeId;
    engine?: string;
    context_length?: number;
    kv_cache?: string;
    engine_config?: EngineCustomConfig;
  }) => req<LoadPlanPreview>("/api/runtime/plan", { method: "POST", body: JSON.stringify(payload) }),
  loadModel: (payload: {
    model_id: string;
    mode: PerformanceModeId;
    engine?: string;
    context_length?: number;
    kv_cache?: string;
    speculative?: boolean;
    engine_config?: EngineCustomConfig;
    keep_existing?: boolean;
    gpu_ids?: string;
  }) => req<RuntimeStatus>("/api/runtime/load", { method: "POST", body: JSON.stringify(payload) }),
  ejectModel: (slotId?: string) =>
    req<RuntimeStatus>("/api/runtime/eject", {
      method: "POST",
      body: slotId ? JSON.stringify({ slot_id: slotId }) : JSON.stringify({}),
    }),
  setPrimarySlot: (slot_id: string) =>
    req<RuntimeStatus>("/api/runtime/set-primary", { method: "POST", body: JSON.stringify({ slot_id }) }),
  runtimeBenchmark: () => req<BenchmarkResult>("/api/runtime/benchmark", { method: "POST" }),
  runtimeBenchmarkSuite: (payload: {
    model_id: string;
    engines?: string[];
    gpu_ids?: string;
    context_length?: number;
    max_tokens?: number;
    warmup_runs?: number;
    include_lmstudio?: boolean;
    debranded?: boolean;
  }) => req<BenchmarkSuiteResult>("/api/runtime/benchmark/suite", { method: "POST", body: JSON.stringify(payload) }),
  hardwareSpeedMatrix: (modelId = "", contextLength = 32768) => {
    const qs = new URLSearchParams({ context_length: String(contextLength) });
    if (modelId) qs.set("model_id", modelId);
    return req<HardwareSpeedMatrix>(`/api/hardware/speed-matrix?${qs.toString()}`);
  },
  config: () => req<Record<string, unknown>>("/api/config"),
  patchConfig: (patch: Record<string, unknown>) =>
    req<Record<string, unknown>>("/api/config", { method: "PATCH", body: JSON.stringify(patch) }),
  appUpdateCheck: (edition?: AppEdition) =>
    req<AppUpdateCheckResult>(edition ? `/api/app/update-check?edition=${edition}` : "/api/app/update-check", { signal: AbortSignal.timeout(30_000), cache: "no-store" }),
  appUpdateDownload: (payload: { download_url: string; mirrors?: string[]; version?: string; filename?: string; sha256?: string }) =>
    req<AppUpdateStatus>("/api/app/update-download", { method: "POST", signal: AbortSignal.timeout(30_000), body: JSON.stringify(payload) }),
  appUpdateStatus: () => req<AppUpdateStatus>("/api/app/update-status", { signal: AbortSignal.timeout(6_000), cache: "no-store" }),
  chatExtractFile: (filename: string, content_base64: string) =>
    req<ChatFileExtractResult>("/api/chat/extract-file", {
      method: "POST",
      body: JSON.stringify({ filename, content_base64 }),
    }),
  plugins: (edition?: AppEdition) =>
    req<PluginsPayload>(edition ? `/api/plugins?edition=${edition}` : "/api/plugins"),
  addons: (edition?: AppEdition) =>
    req<{ edition: string; addons: AddonItem[] }>(edition ? `/api/addons?edition=${edition}` : "/api/addons"),
  checkDriver: (edition?: AppEdition, signal?: AbortSignal) =>
    req<DriverCheckResult>(edition ? `/api/addons/check-driver?edition=${edition}` : "/api/addons/check-driver", { method: "POST", signal }),
  addonTasks: () => req<{ tasks: AddonTask[] }>("/api/addons/tasks"),
  addonTaskDetail: (taskId: string) => req<AddonTask>(`/api/addons/tasks/${encodeURIComponent(taskId)}`),
  installAddon: (addon_id: string, edition?: AppEdition, sudo_password = "", driver_plan?: string) =>
    req<{
      ok: boolean;
      message: string;
      command?: string;
      open_url?: string;
      manual_required?: boolean;
      needs_sudo_password?: boolean;
      addon_id?: string;
      task?: AddonTask;
      output?: string;
    }>(
      "/api/addons/install",
      { method: "POST", body: JSON.stringify({ addon_id, edition, sudo_password, driver_plan }) },
    ),
  installCompanionTool: (tool_id: string, edition?: AppEdition, sudo_password = "") =>
    req<{
      ok: boolean;
      message: string;
      open_url?: string;
      needs_sudo_password?: boolean;
      task?: AddonTask;
    }>(
      "/api/plugins/companion-install",
      { method: "POST", body: JSON.stringify({ addon_id: tool_id, edition, sudo_password }) },
    ),
  // Zero-Login Built-in Tunnel
  tunnelStatus: () => req<TunnelStatus>("/api/tunnel/status"),
  tunnelStart: () => req<TunnelStatus>("/api/tunnel/start", { method: "POST" }),
  tunnelStop: () => req<TunnelStatus>("/api/tunnel/stop", { method: "POST" }),
  tunnelRegenerateKey: () => req<{ api_key: string; tunnel: TunnelStatus }>("/api/tunnel/regenerate-key", { method: "POST" }),
  // One-Click Local 奇点智能体 Import
  importCosmicBot: (use_tunnel = false) =>
    req<{
      ok: boolean;
      cosmic_bots_detected: boolean;
      config_synced: boolean;
      provider_file: string;
      models_file: string;
      base_url: string;
      remote_url: string;
      model_count: number;
      default_model: string;
      message: string;
    }>("/api/integrations/cosmic-bot/import", { method: "POST", body: JSON.stringify({ use_tunnel }) }),
  // CosmicAPI Account Login & Cloud Compute Binding
  gateInfo: (edition?: AppEdition, brief = false) => {
    const params = new URLSearchParams();
    if (edition) params.set("edition", edition);
    if (brief) params.set("brief", "true");
    return req<GateInfo>(`/api/account/gate-info${params.size ? "?" + params : ""}`);
  },
  accountPreferredSite: (force = false) =>
    req<{ site: "global" | "cn"; default_site?: "global" | "cn" }>(
      force ? "/api/account/preferred-site?force=true" : "/api/account/preferred-site",
    ),
  accountStatus: (brief = false) => req<CosmicAccountStatus>(brief ? "/api/account/status?brief=true" : "/api/account/status"),
  accountOAuthStart: (site: "global" | "cn", returnToApp = false) =>
    req<{ auth_url: string; state: string; site: string; origin: string; expires_at: number }>("/api/account/oauth/start", {
      method: "POST",
      body: JSON.stringify({ site, return_to_app: returnToApp }),
    }),
  accountOAuthStatus: (state: string, signal: AbortSignal) =>
    req<{ status: "pending" | "complete" | "failed" | "expired"; reason?: string }>("/api/account/oauth/status", {
      method: "POST", body: JSON.stringify({ state }), signal,
    }),
  accountOAuthCancel: (state: string) =>
    req<{ ok: boolean }>("/api/account/oauth/cancel", {
      method: "POST", body: JSON.stringify({ state }), keepalive: true,
    }),
  accountRemoteUnlock: (payload: { method: "pin"; pin: string } | { method: "password"; password: string }) =>
    req<{ ok: boolean; remote_unlocked: boolean }>("/api/account/remote-unlock", {
      method: "POST", body: JSON.stringify(payload),
    }),
  accountRemoteLock: () => req<{ ok: boolean; remote_unlocked: boolean }>("/api/account/remote-lock", { method: "POST" }),
  setDashboardPassword: (password: string) =>
    req<{ok: boolean; version: number; dashboard_auth: "password"}>("/api/account/dashboard-password", {
      method: "POST", body: JSON.stringify({ password }),
    }),
  getDashboardPin: () => req<{ pin: string; version: number }>("/api/account/dashboard-pin"),
  setDashboardPin: (pin: string) =>
    req<{ ok: boolean; pin: string; version: number }>("/api/account/dashboard-pin", {
      method: "POST",
      body: JSON.stringify({ pin }),
    }),
  ownerChannel: () => req<OwnerChannelStatus>("/api/companion/remote"),
  setOwnerChannel: (enabled: boolean, label: string) =>
    req<OwnerChannelStatus>("/api/companion/remote", {
      method: "POST", body: JSON.stringify({ enabled, label }),
    }),
  accountLogout: () => req<{ ok: boolean }>("/api/account/logout", { method: "POST" }),
  accountProfile: () => req<CosmicProfilePayload>("/api/account/profile"),
  updateAccountProfile: (display_name: string) =>
    req<{ ok: boolean; display_name: string; cloud_synced: boolean; message: string }>("/api/account/profile", {
      method: "PUT",
      body: JSON.stringify({ display_name }),
    }),
  uploadAccountAvatar: (data_url: string, filename = "avatar.png") =>
    req<{ ok: boolean; local_avatar_url: string; avatar_url: string; cloud_synced: boolean; message: string }>(
      "/api/account/avatar",
      { method: "POST", body: JSON.stringify({ data_url, filename }) },
    ),
  accountSwitchSite: (site: "global" | "cn", returnToApp = false) =>
    req<{ ok: boolean; auth_url: string; state: string; site: string; origin: string; expires_at: number }>("/api/account/switch-site", {
      method: "POST",
      body: JSON.stringify({ site, return_to_app: returnToApp }),
    }),
  updateRoiSettings: (hardware_cost_cny: number) =>
    req<{ ok: boolean; hardware_cost_cny: number; local_usage: import("../types").LocalUsageSummary }>(
      "/api/account/roi-settings",
      {
        method: "PUT",
        body: JSON.stringify({ hardware_cost_cny }),
      },
    ),
  // Hardware Tokens Calculator
  estimateHardware: (payload: {
    gpu_model: string;
    gpu_count: number;
    ram_gb: number;
    pcie_gen: number;
    ram_type: "ddr4" | "ddr5";
    ram_channels: number;
    ssd_gb: number;
    hdd_gb: number;
    quant_level: "q2" | "q4" | "q8" | "fp16";
    concurrency: number;
    context_k: number;
    context_tier?: "min" | "mid" | "max" | "custom";
    linux_gpu_unlock: boolean;
    edition?: AppEdition;
    arch_filter?: "all" | "dense" | "moe";
    inference_mode?: "auto" | "cosmic_turbo" | "cosmic_compress" | "cosmic_hyper" | "cosmic_universe" | "standard" | "vllm";
    custom_params_b?: number | null;
    custom_weight_gib?: number | null;
    extra_gpus?: {gpu_model: string; gpu_count: number}[];
    custom_is_moe?: boolean;
    custom_active_b?: number | null;
  }) =>
    req<HardwareCalcPayload>("/api/calculator/estimate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  // Triple Hub: ModelScope + GitHub + HuggingFace
  hubFeatured: () => req<{ items: FeaturedModel[] }>("/api/hub/featured"),
  hubSearch: (
    source: "modelscope" | "github" | "huggingface",
    q: string,
    page = 1,
    opts?: {
      pageSize?: number;
      sort?: HubSortKey;
      sizeTier?: HubSizeTier;
      formatFilter?: HubFormatFilter;
      vendor?: HubVendorFilter;
      signal?: AbortSignal;
    },
  ) => {
    const sp = new URLSearchParams({
      source,
      q,
      page: String(page),
      page_size: String(opts?.pageSize ?? 24),
    });
    if (opts?.sort && opts.sort !== "default") sp.set("sort", opts.sort);
    if (opts?.sizeTier && opts.sizeTier !== "all") sp.set("size_tier", opts.sizeTier);
    if (opts?.formatFilter && opts.formatFilter !== "all") sp.set("format_filter", opts.formatFilter);
    if (opts?.vendor && opts.vendor !== "all") sp.set("vendor", opts.vendor);
    return req<{
      source: string;
      query: string;
      total: number;
      page?: number;
      has_more?: boolean;
      items: HubModelItem[];
      notice?: string;
    }>(`/api/hub/search?${sp.toString()}`, { signal: opts?.signal });
  },
  hubQuickDownload: (source: "modelscope" | "github" | "huggingface", repo_id: string, preferred_file = "", avatar_url = "", reference_bytes?: number | null) =>
    req<{ ok: boolean; source: string; repo_id: string; selected_files: HubFileItem[]; tasks: DownloadTask[]; group?: DownloadGroupSummary }>(
      "/api/hub/quick-download",
      { method: "POST", body: JSON.stringify({ source, repo_id, preferred_file, avatar_url, reference_bytes }) },
    ),
  hubFiles: (source: "modelscope" | "github" | "huggingface", repoId: string) =>
    req<{ source: string; repo_id: string; files: HubFileItem[]; total_files: number }>(
      `/api/hub/files?source=${source}&repo_id=${encodeURIComponent(repoId)}`,
    ),
  downloads: () => req<{ tasks: DownloadTask[]; groups?: DownloadGroupSummary[] }>("/api/downloads"),
  downloadGroups: () => req<{ groups: DownloadGroupSummary[] }>("/api/downloads/groups"),
  startDownloadGroup: (payload: {
    source: string;
    repo_id: string;
    files: { name?: string; path?: string; url?: string; download_url?: string; size_bytes?: number; sha256?: string; alternate_urls?: string[] }[];
    avatar_url?: string;
    group_id?: string;
  }) => req<DownloadGroupSummary>("/api/downloads/groups", { method: "POST", body: JSON.stringify(payload) }),
  retryDownloadGroup: (groupId: string) =>
    req<DownloadGroupSummary>(`/api/downloads/groups/${encodeURIComponent(groupId)}/retry`, { method: "POST" }),
  startDownload: (payload: {
    source: string;
    repo_id: string;
    filename: string;
    url: string;
    total_bytes: number;
    expected_sha256?: string;
    avatar_url?: string;
  }) => req<DownloadTask>("/api/downloads", { method: "POST", body: JSON.stringify(payload) }),
  cancelDownload: (id: string) => req<DownloadTask>(`/api/downloads/${id}/cancel`, { method: "POST" }),
  retryDownload: (id: string) => req<DownloadTask>(`/api/downloads/${id}/retry`, { method: "POST" }),
  deleteDownload: (id: string) => req<{ deleted: boolean }>(`/api/downloads/${id}`, { method: "DELETE" }),
  gatewayLogs: () => req<{ entries: GatewayLogEntry[] }>("/api/gateway/logs"),
  gatewayLive: () => req<GatewayLivePayload>("/api/gateway/live"),
  gatewayKeys: () => req<{ primary_key: string; keys: GatewayApiKeyItem[] }>("/api/gateway/keys"),
  createGatewayKey: (name: string) =>
    req<{ ok: boolean; key: GatewayApiKeyItem; keys: GatewayApiKeyItem[] }>("/api/gateway/keys", {
      method: "POST",
      body: JSON.stringify({ name }),
    }),
  deleteGatewayKey: (id: string) =>
    req<{ ok: boolean; keys: GatewayApiKeyItem[] }>(`/api/gateway/keys/${encodeURIComponent(id)}`, { method: "DELETE" }),
  finetuneStatus: (edition?: AppEdition) =>
    req<FinetuneStatus>(edition ? `/api/finetune/status?edition=${edition}` : "/api/finetune/status"),
  finetunePreset: (edition: AppEdition, paradigm: string, modelSizeGib = 8) =>
    req<FinetunePreset>(
      `/api/finetune/preset?edition=${edition}&paradigm=${encodeURIComponent(paradigm)}&model_size_gib=${modelSizeGib}`,
    ),
  finetuneInstall: (edition?: AppEdition, upgradeExtras = false) => {
    const qs = new URLSearchParams();
    if (edition) qs.set("edition", edition);
    if (upgradeExtras) qs.set("upgrade_extras", "true");
    const q = qs.toString();
    return req<{ ok: boolean; already_running?: boolean; status: FinetuneStatus }>(
      q ? `/api/finetune/install?${q}` : "/api/finetune/install",
      { method: "POST" },
    );
  },
  finetuneSampleDataset: (paradigm = "sft", edition?: AppEdition) =>
    req<{ ok: boolean; data_dir: string; train_file?: string; train_samples: number; valid_samples: number; message: string }>(
      edition ? `/api/finetune/sample-dataset?edition=${edition}` : "/api/finetune/sample-dataset",
      { method: "POST", body: JSON.stringify({ paradigm, edition }) },
    ),
  finetuneUploadDataset: (payload: { filename: string; content_base64: string; paradigm: string; edition?: AppEdition }) =>
    req<{ ok: boolean; data_dir: string; train_file?: string; train_samples: number; valid_samples: number; message: string }>(
      "/api/finetune/upload-dataset",
      { method: "POST", body: JSON.stringify(payload) },
    ),
  finetuneTrain: (payload: {
    paradigm: string;
    model_path: string;
    model_name?: string;
    data_dir: string;
    train_type: string;
    distributed: string;
    gpu_ids?: string;
    epochs?: number;
    max_steps?: number;
    batch_size?: number;
    grad_accum?: number;
    learning_rate?: number;
    max_length?: number;
    lora_rank?: number;
    lora_alpha?: number;
    target_modules?: string;
    warmup_ratio?: number;
    save_steps?: number;
    eval_steps?: number;
    precision?: string;
    grad_checkpoint?: boolean;
    use_fast_kernel?: boolean;
    reward_funcs?: string[];
    custom_reward_code?: string;
    num_generations?: number;
    beta?: number;
    temperature?: number;
    max_completion_length?: number;
    use_vllm_rollout?: boolean;
    freeze_vit?: boolean;
    extra_args?: string;
    auto_eject_runtime?: boolean;
  }) => req<FinetuneStatus>("/api/finetune/train", { method: "POST", body: JSON.stringify(payload) }),
  finetuneFuse: (output_name = "", edition?: AppEdition) =>
    req<{ ok: boolean; fused_path: string; model_name: string; status: FinetuneStatus }>(
      "/api/finetune/fuse",
      { method: "POST", body: JSON.stringify({ output_name, edition }) },
    ),
  finetuneStart: (port = 7860) => req<FinetuneStatus>("/api/finetune/start", { method: "POST", body: JSON.stringify({ port }) }),
  finetuneStop: (edition?: AppEdition) =>
    req<FinetuneStatus>(edition ? `/api/finetune/stop?edition=${edition}` : "/api/finetune/stop", { method: "POST" }),
  finetuneAppleSampleDataset: (paradigm = "sft") =>
    req<{ ok: boolean; data_dir: string; train_samples: number; valid_samples: number; message: string }>(
      "/api/finetune/apple/sample-dataset",
      { method: "POST", body: JSON.stringify({ paradigm }) },
    ),
  finetuneAppleTrain: (payload: {
    model_path: string;
    model_name?: string;
    data_dir: string;
    paradigm?: string;
    fine_tune_type?: string;
    iters?: number;
    batch_size?: number;
    learning_rate?: number;
    num_layers?: number;
    max_seq_length?: number;
    grad_checkpoint?: boolean;
    beta?: number;
    num_generations?: number;
    temperature?: number;
    max_completion_length?: number;
    auto_eject_runtime?: boolean;
  }) =>
    req<FinetuneStatus>("/api/finetune/apple/train", { method: "POST", body: JSON.stringify(payload) }),
  finetuneAppleFuse: (output_name = "") =>
    req<{ ok: boolean; fused_path: string; model_name: string; status: FinetuneStatus }>(
      "/api/finetune/apple/fuse",
      { method: "POST", body: JSON.stringify({ output_name }) },
    ),
  // Multimodal Studio (Speech · Video · Digital Human)
  mediaStatus: (edition?: AppEdition) =>
    req<import("../types").MediaStudioStatus>(edition ? `/api/media/status?edition=${edition}` : "/api/media/status"),
  mediaInstallEngine: (engine_id: string, edition?: AppEdition) =>
    req<{ ok: boolean; already_running?: boolean; status: import("../types").MediaStudioStatus }>(
      `/api/media/engines/${encodeURIComponent(engine_id)}/install${edition ? `?edition=${edition}` : ""}`,
      { method: "POST" },
    ),
  mediaDownloadModel: (model_id: string, edition?: AppEdition) =>
    req<{ ok: boolean; already_running?: boolean; status: import("../types").MediaStudioStatus }>(
      `/api/media/models/${encodeURIComponent(model_id)}/download${edition ? `?edition=${edition}` : ""}`,
      { method: "POST" },
    ),
  mediaDeleteModel: (model_id: string, edition?: AppEdition) =>
    req<{ ok: boolean; status: import("../types").MediaStudioStatus }>(
      `/api/media/models/${encodeURIComponent(model_id)}${edition ? `?edition=${edition}` : ""}`,
      { method: "DELETE" },
    ),
  mediaAddVoice: (payload: { name: string; data_url: string; filename: string; ref_text?: string; lang?: string }) =>
    req<{ ok: boolean; voice: import("../types").MediaVoiceItem; voices: import("../types").MediaVoiceItem[] }>(
      "/api/media/voices",
      { method: "POST", body: JSON.stringify(payload) },
    ),
  mediaDeleteVoice: (voice_id: string) =>
    req<{ ok: boolean; voices: import("../types").MediaVoiceItem[] }>(
      `/api/media/voices/${encodeURIComponent(voice_id)}`,
      { method: "DELETE" },
    ),
  mediaAddAvatar: (payload: { name: string; data_url: string; filename: string; default_voice?: string }) =>
    req<{ ok: boolean; avatar: import("../types").MediaAvatarItem; avatars: import("../types").MediaAvatarItem[] }>(
      "/api/media/avatars",
      { method: "POST", body: JSON.stringify(payload) },
    ),
  mediaDeleteAvatar: (avatar_id: string) =>
    req<{ ok: boolean; avatars: import("../types").MediaAvatarItem[] }>(
      `/api/media/avatars/${encodeURIComponent(avatar_id)}`,
      { method: "DELETE" },
    ),
  mediaCancelTask: (task_id: string) =>
    req<{ ok: boolean; task: import("../types").MediaTaskItem }>(
      `/api/media/tasks/${encodeURIComponent(task_id)}/cancel`,
      { method: "POST" },
    ),
  mediaDeleteTask: (task_id: string) =>
    req<{ ok: boolean }>(`/api/media/tasks/${encodeURIComponent(task_id)}`, { method: "DELETE" }),
  mediaSynthesizeSpeech: async (payload: {
    input: string;
    model?: string;
    voice?: string;
    response_format?: "wav" | "mp3";
    speed?: number;
    ref_audio_base64?: string;
    ref_text?: string;
  }): Promise<{ blobUrl: string; engine: string; duration: string; mime: string }> => {
    const res = await fetch(`${getApiBase()}/v1/audio/speech`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        msg = j.detail || j.error?.message || msg;
      } catch {
        /* noop */
      }
      throw new Error(msg);
    }
    const blob = await res.blob();
    return {
      blobUrl: URL.createObjectURL(blob),
      engine: res.headers.get("x-cosmic-media-engine") || "cosmic-speech",
      duration: res.headers.get("x-cosmic-audio-duration") || "0",
      mime: blob.type || "audio/wav",
    };
  },
  mediaTranscribeAudio: (payload: {
    audio_base64: string;
    filename: string;
    model?: string;
    language?: string;
    response_format?: "json" | "srt";
  }) =>
    req<{ text: string; language?: string; duration?: number; srt?: string; segments?: { start: number; end: number; text: string }[] }>(
      "/v1/audio/transcriptions",
      { method: "POST", body: JSON.stringify(payload) },
    ),
  mediaCreateImage: (payload: {
    prompt: string;
    model: string;
    negative_prompt?: string;
    image_base64?: string;
    size?: string;
    steps?: number;
    guidance_scale?: number;
    auto_eject_llm?: boolean;
  }) =>
    req<import("../types").MediaTaskItem>("/v1/images/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  mediaCreateVideo: (payload: {
    prompt: string;
    model: string;
    negative_prompt?: string;
    image_base64?: string;
    size?: string;
    seconds?: number;
    fps?: number;
    steps?: number;
    guidance_scale?: number;
    auto_eject_llm?: boolean;
  }) =>
    req<import("../types").MediaTaskItem>("/v1/videos", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  mediaCreateDigitalHuman: (payload: {
    model: string;
    avatar_id?: string;
    avatar_image_base64?: string;
    avatar_video_base64?: string;
    text?: string;
    voice?: string;
    tts_model?: string;
    audio_base64?: string;
    aspect_ratio?: "9:16" | "16:9" | "1:1";
    resolution?: "480p" | "720p" | "1080p";
    subtitle?: boolean;
    fps?: number;
    title_badge?: string;
    auto_eject_llm?: boolean;
  }) =>
    req<import("../types").MediaTaskItem>("/v1/digital-human/generations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

export function fmtBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v.toFixed(v >= 100 ? 0 : v >= 10 ? 1 : 2)} ${units[i]}`;
}

export function fmtCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n || 0);
}
