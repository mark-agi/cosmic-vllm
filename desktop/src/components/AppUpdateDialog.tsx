import React, { useCallback, useEffect, useRef, useState } from "react";
import { version as buildVersion } from "../../package.json";
import { api, fmtBytes } from "../lib/api";
import { manualDownload, matchesOffer, readyInstaller } from "../lib/appUpdate";
import type { AppEdition, AppUpdateCheckResult, AppUpdateStatus } from "../types";
import { IconDownload, IconRefresh, IconX } from "./Icons";

interface Props {
  edition: AppEdition;
  onInfo: (info: AppUpdateCheckResult | null) => void;
  onClose: () => void;
}

export function AppUpdateDialog({ edition, onInfo, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const request = useRef(0);
  const [info, setInfo] = useState<AppUpdateCheckResult | null>(null);
  const [progress, setProgress] = useState<AppUpdateStatus | null>(null);
  const [phase, setPhase] = useState<"checking" | "ready" | "downloading" | "installing">("checking");
  const [message, setMessage] = useState("");
  const manual = manualDownload(info, edition);
  const busy = phase !== "ready";

  const check = useCallback(async () => {
    const id = ++request.current;
    setPhase("checking");
    setInfo(null);
    setMessage("");
    try {
      const result = await api.appUpdateCheck(edition);
      if (id !== request.current) return;
      if (!result.ok || result.edition !== edition) throw new Error("更新清单与本机不匹配");
      if (result.current_version !== buildVersion) {
        throw new Error(`本机网关 v${result.current_version} 与客户端 v${buildVersion} 不一致，请彻底退出后重启奇点工厂。`);
      }
      setInfo(result);
      onInfo(result);
    } catch (e) {
      if (id !== request.current) return;
      onInfo(null);
      setMessage(`检查失败 · ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      if (id === request.current) setPhase("ready");
    }
  }, [edition, onInfo]);

  useEffect(() => {
    const node = dialog.current;
    node?.showModal();
    void check();
    return () => { request.current++; node?.close(); };
  }, [check]);

  async function install() {
    if (!info?.has_update || busy || info.offline) return;
    const id = ++request.current;
    setMessage("");
    setProgress(null);
    setPhase("downloading");
    try {
      let state = await api.appUpdateDownload({
        download_url: info.download_url, mirrors: info.mirrors || [],
        version: info.latest_version, filename: info.filename, sha256: info.sha256,
      });
      while (id === request.current && state.status === "downloading") {
        if (!matchesOffer(info, state)) throw new Error("下载版本已变更，请重新检查更新。");
        setProgress(state);
        await new Promise((resolve) => window.setTimeout(resolve, 700));
        if (id !== request.current) return;
        state = await api.appUpdateStatus();
      }
      if (id !== request.current) return;
      const file = readyInstaller(info, state);
      if (!file) throw new Error(state.error || "安装包与所选更新不符，请重新检查更新。");
      if (!window.cosmic?.openUpdateInstaller) {
        setMessage(`下载校验完成 · ${file}`);
        return;
      }
      setPhase("installing");
      const result = await window.cosmic.openUpdateInstaller(file);
      if (!result.ok) throw new Error(result.error || "未能启动安装程序");
      if (id === request.current) setMessage("已启动安装程序，请按系统提示完成更新。");
    } catch (e) {
      if (id === request.current) setMessage(`更新未完成 · ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      if (id === request.current) setPhase("ready");
    }
  }

  return <dialog ref={dialog} className="cosmic-modal" style={{ width: "min(490px, 94vw)" }}
    aria-labelledby="app-update-title" onCancel={(event) => { event.preventDefault(); onClose(); }}>
    <div className="modal-card">
      <div className="modal-head">
        <h2 id="app-update-title" className="modal-title">软件更新 · v{buildVersion}</h2>
        <button type="button" className="btn btn-sm" onClick={onClose} aria-label="关闭更新"><IconX size={15} /></button>
      </div>
      <div className="modal-body" style={{ display: "grid", gap: 12 }}>
        <div role="status" aria-live="polite">
          {phase === "checking" ? "正在检查更新…" : phase === "installing" ? "正在复核安装包…"
            : phase === "downloading" ? "正在下载并校验…" : message || info?.message}
        </div>
        {phase === "downloading" && <>
          {progress && <>
            <progress max={100} value={progress.progress} style={{ width: "100%" }} />
            <small>{progress.progress}% · {fmtBytes(progress.downloaded_bytes)} · {fmtBytes(progress.speed_bps)}/s</small>
          </>}
          <small>关闭后下载仍会继续。再次点击更新即可校验并安装。</small>
        </>}
        {info?.has_update && info.release_notes && <div style={{ whiteSpace: "pre-wrap" }}>{info.release_notes}</div>}
        {manual && <div style={{ display: "grid", gap: 8 }}>
          <strong>手动安装 · v{manual.version}</strong>
          <span>{edition === "windows"
            ? manual.publisher_signature === "unsigned" ? "Windows 安装包未签名。" : "Windows 安装包需自行核对发布者。"
            : manual.notarized ? "Mac 安装包需自行核对发布者。" : "Mac 安装包未经 Apple 公证。"}
            系统可能拦截，软件不会自动安装此包。</span>
          <details><summary>文件与 SHA-256</summary>
            <code style={{ overflowWrap: "anywhere" }}>{manual.filename}<br />{manual.sha256}</code>
          </details>
          <a className="btn btn-sm" href={manual.url} target="_blank" rel="noopener noreferrer">
            <IconDownload size={14} /> 从官网下载 v{manual.version}
          </a>
        </div>}
      </div>
      <div className="modal-foot">
        <button className="btn btn-sm" disabled={busy} onClick={() => void check()}>
          <IconRefresh size={14} /> 重新检查
        </button>
        {info?.has_update && !info.offline && <button className="btn btn-primary btn-sm" disabled={busy} onClick={() => void install()}>
          <IconDownload size={14} /> {window.cosmic?.openUpdateInstaller ? "一键更新到" : "下载并校验"} v{info.latest_version}
        </button>}
      </div>
    </div>
  </dialog>;
}
