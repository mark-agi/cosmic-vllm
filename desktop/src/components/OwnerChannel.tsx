import React, { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import type { OwnerChannelStatus } from "../types";
import { IconCloud, IconArrowUpRight } from "./Icons";

const destinations = new Set(["https://cosmicapi.online/channel/", "https://xn--api-o99fw79b.com/channel/"]);

const statusLabel = (s: OwnerChannelStatus | null) =>
  !s ? "正在检查" : !s.enabled ? s.disconnecting ? "正在下线" : "本机已关闭" : s.online ? "在线" :
  s.reason === "unavailable" ? "站点暂未开放" : s.reason === "sign_in" ? "请重新登录" :
  s.reason === "connection" ? "正在重连" : "正在连接";

export function OwnerChannel({ hasPassword, setPassword, onChange }: {
  hasPassword: boolean;
  setPassword: () => void;
  onChange: () => void;
}) {
  const [state, setState] = useState<OwnerChannelStatus | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const latest = useRef(0);

  useEffect(() => {
    if (busy) return;
    let gone = false;
    let timer = 0;
    async function read() {
      const ticket = ++latest.current;
      try {
        const data = await api.ownerChannel();
        if (gone || latest.current !== ticket) return;
        setState(data);
        setError("");
      } catch {
        if (!gone && latest.current === ticket) {
          setState(null);
          setError("无法读取连接状态，正在重试。");
        }
      } finally {
        if (!gone) timer = window.setTimeout(read, document.hidden ? 20000 : 4000);
      }
    }
    void read();
    return () => { gone = true; window.clearTimeout(timer); };
  }, [busy, hasPassword]);

  async function change(enabled: boolean) {
    if (busy) return;
    latest.current++;
    setBusy(true);
    setError("");
    try {
      const updated = await api.setOwnerChannel(enabled, enabled ? (draft ?? state?.label ?? "").trim() : "");
      setState(updated);
      setEditing(false);
      setDraft(null);
      onChange();
    } catch (e) {
      setError(e instanceof Error ? e.message : "未能保存更改，请重试。");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="glass-card" aria-label="我的设备" style={{display:"grid", alignContent:"start", gap:13}}>
      <div style={{display:"flex", alignItems:"center", flexWrap:"wrap", gap:8}}>
        <IconCloud size={16} />
        <strong style={{fontSize:15, flex:1}}>我的设备</strong>
        <span role="status" style={{fontSize:12, color: state?.online ? "var(--ok)" : "var(--ink-secondary)"}}>
          {error && !state ? "状态未知" : statusLabel(state)}
        </span>
      </div>
      <div style={{fontSize:13, lineHeight:1.65, color:"var(--ink-secondary)"}}>
        {state?.enabled
          ? <><strong style={{wordBreak:"break-word", color:"var(--ink)"}}>{state.label}</strong>
              {state.online ? " 已连接。请使用同一账号和远程管理密码解锁。" :
                state.reason === "unavailable" ? " 已保存。本站开放远程管理后将自动连接。" :
                " 未在线。此时仍可在本机使用模型。"}</>
          : state?.disconnecting ? "本机已停止接受远程操作，正在通知站点移除设备。"
          : state?.disconnect_unconfirmed ? "本机已停止接受远程操作。站点尚未确认，设备列表可能暂时保留这台电脑。"
          : "让登录同一账号的奇点、手机和网页查看这台电脑，启动模型或发起对话。"}
      </div>
      {editing && state && <form style={{display:"grid",gap:9}} onSubmit={e => { e.preventDefault(); void change(true); }}>
        <label htmlFor="companion-name" style={{fontSize:12}}>设备名称</label>
        <input id="companion-name" required className="input" maxLength={42} value={draft ?? state.label}
          placeholder="例如，工作室电脑" onChange={e=>setDraft(e.target.value)} />
        <div style={{fontSize:12, lineHeight:1.6, color:"var(--ink-secondary)"}}>
          设备名、解锁请求和对话会经当前站点中转。模型密钥只留在本机。关闭连接后，本机仍保持登录。
        </div>
        <div style={{display:"flex", gap:8, flexWrap:"wrap"}}>
          <button className="btn btn-primary btn-sm" disabled={busy || !(draft ?? state.label).trim()} type="submit">
            {state.enabled ? "保存并重新连接" : "确认开启"}
          </button>
          <button className="btn btn-sm" type="button" disabled={busy} onClick={() => {setEditing(false); setDraft(null);}}>取消</button>
        </div>
      </form>}
      {!editing && state && <div style={{display:"flex", gap:8, alignItems:"center", flexWrap:"wrap"}}>
        {state.online && destinations.has(state.url) &&
          <a className="btn btn-primary btn-sm" href={state.url} target="_blank" rel="noopener noreferrer">打开控制台 <IconArrowUpRight size={13}/></a>}
        {state.ready ?
          <button type="button" className={state.enabled ? "btn btn-sm" : "btn btn-primary btn-sm"} disabled={busy}
            onClick={()=>setEditing(true)}>{state.enabled ? "改名" : "开启远程管理"}</button>
          : !hasPassword ?
            <button type="button" className="btn btn-sm" onClick={setPassword}>先设置远程管理密码</button> :
            <span style={{fontSize:12}}>请先在主机上登录。</span>}
        {state.enabled && <button type="button" className="btn btn-sm" disabled={busy} onClick={()=>void change(false)}>关闭连接</button>}
      </div>}
      {error && <div role="alert" style={{fontSize:12, lineHeight:1.55, color:"var(--danger)"}}>{error}</div>}
    </section>
  );
}
