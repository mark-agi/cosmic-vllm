import React, { useEffect, useRef, useState } from "react";
import { IconSend, IconStop } from "./Icons";
import { type ChatLine, type RemoteSlot, streamRemoteChat } from "../lib/remoteDashboard";

export function RemoteChat({ slot }: { slot: RemoteSlot }) {
  const [draft, setDraft] = useState("");
  const [chat, setChat] = useState<ChatLine[]>([]);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const stream = useRef<AbortController | null>(null);
  const log = useRef<HTMLDivElement>(null);
  useEffect(() => () => stream.current?.abort(), []);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [chat]);
  async function send(event: React.FormEvent) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || stream.current) return;
    const controller = new AbortController();
    const messages = [...chat, { role: "user" as const, content: text }];
    const display = (content: string) => setChat([...messages, {role: "assistant", content}]);
    stream.current = controller;
    setPending(true);
    setError("");
    setDraft("");
    display("");
    let partial = "";
    try {
      await streamRemoteChat(slot, messages.slice(-15), controller.signal, next => { partial = next; display(next); });
    } catch (e) {
      if (!partial) { setChat(chat); setDraft(value => value || text); }
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "没有收到回复。");
    } finally {
      setPending(false);
      stream.current = null;
    }
  }
  return <section className="rd-chat">
    {chat.length > 0 && <div className="rd-conversation" role="log" ref={log}>{chat.map((m, i) =>
      <div className={m.role} key={i}>{m.content || <span role="status">正在生成…</span>}</div>
    )}</div>}
    {error && <p role="alert" className="rd-error">{error}</p>}
    <form onSubmit={send}>
      <textarea rows={1} aria-label="消息" value={draft} placeholder="和这台机器的模型对话" onChange={e => setDraft(e.target.value)}
        onKeyDown={e => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            e.currentTarget.form?.requestSubmit();
          }
        }} />
      {pending
        ? <button type="button" aria-label="停止生成" onClick={() => stream.current?.abort()}><IconStop size={17} /></button>
        : <button type="submit" aria-label="发送" disabled={!draft.trim()}><IconSend size={17} /></button>}
    </form>
  </section>;
}
