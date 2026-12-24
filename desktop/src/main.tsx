import { factoryName, isChinese } from "./lib/brand";
import { resumeLocalLogin } from "./lib/browserLogin";
import React from "react";
import ReactDOM from "react-dom/client";
import "./styles/theme.css";
import { App } from "./App";
import { version as buildVersion } from "../package.json";

document.title = `${factoryName} v${buildVersion}`;

document.documentElement.lang = isChinese ? "zh-CN" : "en";
if (window.cosmic?.softwareUi) {
  document.documentElement.dataset.softwareUi = "1";
}
resumeLocalLogin();
window.addEventListener("pageshow", event => {
  if (event.persisted) resumeLocalLogin();
});

class WorkspaceBoundary extends React.Component<React.PropsWithChildren, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <main role="alert" style={{ margin: "12vh auto", maxWidth: 460, padding: 24 }}>
        <h2>工作台显示异常</h2>
        <p>重新加载界面后，请在「引擎与硬件」查看安装状态。</p>
        <button className="btn btn-primary" onClick={() => window.location.reload()}>重新加载界面</button>
      </main>
    );
  }
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <WorkspaceBoundary><App /></WorkspaceBoundary>
  </React.StrictMode>,
);
