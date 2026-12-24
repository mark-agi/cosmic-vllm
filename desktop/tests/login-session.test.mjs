import { test } from "node:test";
import assert from "node:assert/strict";
import { isLoginState, runLogin } from "../src/lib/loginSession.ts";

const hosts = { cn: "https://xn--api-o99fw79b.com", global: "https://cosmicapi.online" };
const state = "a".repeat(43);
function ticket(site) {
  const origin = hosts[site];
  const suffix = new URLSearchParams({ mode: "login", redirect: "/desktop-auth/complete?state=" + state });
  return { auth_url: origin + "/sign-in?" + suffix, site, origin, state, expires_at: Date.now()/1000 + 200 };
}
const fault = (status, reason) => Object.assign(new Error("do not expose this body"), {status, reason});
function fixture(setup = {}, opts = {}) {
  const seen = [], control = new AbortController();
  const api = {
    async accountOAuthStart(site) { seen.push("start:"+site); return ticket(site); },
    async accountSwitchSite(site) { seen.push("switch:"+site); return ticket(site); },
    async accountOAuthStatus(id) { assert.equal(id, state); seen.push("check"); return {status: "complete"}; },
    async accountOAuthCancel(id) { assert.equal(id, state); seen.push("cancel"); },
    ...setup,
  };
  const options = {site:"cn", signal:control.signal, automatic:true, chinese:false,
    async open(url) { seen.push("open:"+new URL(url).origin); },
    closed:()=>false, stage:s=>seen.push(s), delay:async()=>{}, ...opts};
  return { api, options, control, seen, login:()=>runLogin(api,options) };
}
for (const site of ["cn","global"]) {
  test(site+" opens and persists only a fully authorized site", async()=>{
    const trial = fixture({}, {site});
    assert.equal(await trial.login(), site);
    assert.deepEqual(trial.seen,["connecting","start:"+site,"open:"+hosts[site],"waiting","check"]);
    trial.control.abort();
    assert.ok(!trial.seen.includes("cancel"));
  });
  for (const status of [451, 502, 503, 504, undefined]) {
    test(site + " retries once on status " + status + " before opening a fresh login", async () => {
      const alternate = site === "cn" ? "global" : "cn";
      const t = fixture({
        async accountOAuthStart(candidate) {
          t.seen.push(candidate);
          if (candidate === site) throw fault(status);
          return ticket(candidate);
        },
      }, { site });
      assert.equal(await t.login(), alternate);
      assert.deepEqual(t.seen, ["connecting", site, alternate, "open:" + hosts[alternate], "waiting", "check"]);
    });
  }
}
for (const status of [400,401,403,404,408,429,500]) {
  test("no site switch for status "+status,async()=>{
    const t=fixture({async accountOAuthStart(site){t.seen.push(site);throw fault(status);}});
    await assert.rejects(t.login(),e=>!e.message.includes("expose"));
    assert.deepEqual(t.seen,["connecting","cn"]);
  });
}
test("no site switch on explicit denial (502 denied)", async () => {
  const t = fixture({ async accountOAuthStart(site) { t.seen.push(site); throw fault(502, "denied"); } });
  await assert.rejects(t.login(), /declined/);
  assert.deepEqual(t.seen, ["connecting", "cn"]);
});
test("falls back once and reports timeout when both sites fail with 504", async () => {
  const t = fixture({ async accountOAuthStart(site) { t.seen.push(site); throw fault(504); } });
  await assert.rejects(t.login(), /timed out/);
  assert.deepEqual(t.seen, ["connecting", "cn", "global"]);
});
test("emits onAuthUrl before opening login window", async () => {
  const emitted = [];
  const t = fixture({}, { onAuthUrl: (url, site) => emitted.push([site, url]) });
  assert.equal(await t.login(), "cn");
  assert.equal(emitted.length, 1);
  assert.equal(emitted[0][0], "cn");
  assert.ok(emitted[0][1].startsWith(hosts.cn + "/sign-in?"));
});
for (const switching of [true,false]) {
  test("manual account operation keeps selected site "+switching,async()=>{
    const fail=async site=>{t.seen.push(site);throw fault(451);};
    const t=fixture({accountOAuthStart:fail,accountSwitchSite:fail},{switching,automatic:!switching?false:true});
    await assert.rejects(t.login(),/unavailable on your network/);
    assert.deepEqual(t.seen,["connecting","cn"]);
  });
}
for (const [why,match] of [["timeout",/timed out/],["network",/could not reach/i],["denied",/declined/],["site_region",/unavailable on your network/]]) {
  test("exchange "+why+" leaves account and site untouched",async()=>{
    const t=fixture({async accountOAuthStatus(){return {status:"failed",reason:why};}});
    await assert.rejects(t.login(),match);
    assert.deepEqual(t.seen,["connecting","start:cn","open:"+hosts.cn,"waiting","cancel"]);
  });
}
for (const [label,change] of [
  ["expired",f=>f.expires_at=0],["clock",f=>f.expires_at=NaN],["protocol",f=>f.auth_url=f.auth_url.replace("https:","http:")],
  ["wrong-site",f=>f.site="global"],["origin",f=>f.origin=hosts.global],["nested",f=>f.auth_url+="&redirect=another"],
  ["unknown host",f=>f.auth_url=f.auth_url.replace(hosts.cn,"https://fixture.invalid")],["fragment",f=>f.auth_url+="#foo"],
  ["short state",f=>f.state="short"],["empty",f=>f.auth_url=""],["mode",f=>f.auth_url=f.auth_url.replace("login","register")],
]) test("rejects a "+label+" ticket before navigation",async()=>{
  const t=fixture({async accountOAuthStart(site){const f=ticket(site);change(f);return f;}});
  await assert.rejects(t.login(),/Invalid login/);
  assert.equal(t.seen.filter(x=>x.startsWith("open:")).length,0);
  assert.equal(t.seen.filter(x=>x==="cancel").length,label==="short state"?0:1);
});
test("abort before launch",async()=>{
  const t=fixture();t.control.abort();assert.equal(await t.login(),undefined);assert.deepEqual(t.seen,[]);
});
test("abort while the new login is starting",async()=>{
  const t=fixture({async accountOAuthStart(s){t.control.abort();return ticket(s);}});
  assert.equal(await t.login(),undefined);assert.deepEqual(t.seen,["connecting","cancel"]);
});
test("a delayed status response cannot persist a cancelled login",async()=>{
  const t=fixture({async accountOAuthStatus(){t.control.abort();return {status:"complete"};}});
  assert.equal(await t.login(),undefined);assert.equal(t.seen.filter(x=>x==="cancel").length,1);
});
test("transient poll failures do not restart authorization",async()=>{
  let n=0;
  const t=fixture({async accountOAuthStatus(){if(++n<=2)throw fault(504);return {status:"complete"};}});
  assert.equal(await t.login(),"cn");assert.equal(n,3);assert.ok(!t.seen.includes("cancel"));
});
test("closing the window cancels the request",async()=>{
  const t=fixture({}, {closed:()=>true,chinese:true});
  await assert.rejects(t.login(),/窗口已关闭/);assert.equal(t.seen.at(-1),"cancel");
});
test("browser navigation error cancels the request",async()=>{
  const t=fixture({}, {async open(){throw new Error("no handler");}});
  await assert.rejects(t.login(),/no handler/);assert.equal(t.seen.at(-1),"cancel");
});

test("same-tab transfer never reports success before the callback and does not poll", async()=>{
  const t=fixture({}, {navigate:(url,token)=>{
    assert.equal(token,state);
    assert.equal(new URL(url).origin,hosts.cn);
    t.seen.push("navigate");
  }});
  assert.equal(await t.login(),"navigating");
  t.control.abort();
  assert.deepEqual(t.seen,["connecting","start:cn","navigate"]);
});
test("when navigation fails the pending login is retired", async()=>{
  const t=fixture({}, {navigate:()=>{throw new Error("navigation failed")}});
  await assert.rejects(t.login(),/navigation failed/);
  assert.deepEqual(t.seen,["connecting","start:cn","cancel"]);
});
test("same-tab fallback starts a fresh login for the correct site only", async()=>{
  const sites=[];
  const t=fixture({async accountOAuthStart(site,redirect){
    sites.push([site,redirect]);
    if (site==="cn") throw fault(451);
    return ticket(site);
  }},{navigate:(url)=>assert.equal(new URL(url).origin,hosts.global)});
  assert.equal(await t.login(),"navigating");
  assert.deepEqual(sites,[["cn",true],["global",true]]);
});
test("a manual site change passes the browser hint and does not switch automatically",async()=>{
  const t=fixture({async accountSwitchSite(site,redirect){
    assert.equal(redirect,true);throw fault(451);
  }},{switching:true,navigate:()=>assert.fail("should stay on current page")});
  await assert.rejects(t.login(),/site is unavailable/);
  assert.deepEqual(t.seen,["connecting"]);
});

test("the same Base64URL state is accepted at startup, redirect, Back and cancellation",()=>{
  for (const v of ["a".repeat(43),"W_8-xYz"+"4".repeat(36)]) assert.equal(isLoginState(v),true);
  for (const v of [null,undefined,{},[],42,"","w".repeat(42),"a".repeat(44),"/".repeat(43),String.fromCharCode(92).repeat(43)]) assert.equal(isLoginState(v),false);
});

import { authorizeDesktopLogin, readLoginLaunch } from "../electron/login-launch.ts";

for (const site of ["cn", "global"]) {
  const other = site === "cn" ? "global" : "cn";
  const agi = "https://cosmicagi.cn/connect/desktop?site=" + site + "#" + state;
  const flow = { ...ticket(site), auth_url: agi };
  test(site + " direct AGI uses the selected site and pending state", async () => {
    const urls = [];
    const start = async () => flow;
    const t = fixture({ accountOAuthStart: start }, { site, async open(url) { urls.push(url); } });
    assert.equal(await t.login(), site);
    const web = fixture({accountSwitchSite: start}, {site, switching: true, navigate(url, st) {
      assert.equal(st, state); urls.push(url);
    }});
    assert.equal(await web.login(), "navigating");
    assert.deepEqual(urls, [agi, agi]);
  });
  for (const [key, bad] of Object.entries({
    extra: agi+"?", duplicate: agi.replace("#","&site="+site+"#"), injected: agi.replace(".cn/",".cn@localhost/"),
    port: agi.replace(".cn/",".cn:443/"), subpath: agi.replace("/connect","/docs/../connect"), user: agi.replace("//","//name@"),
    encoding: agi.replace("connect","%63onnect"), query: agi.replace("#","&state="), control: agi+"\n", scheme: agi.replace("https","http"),
    empty: agi.split("#")[0], legacy: ticket(site).auth_url+"#", old: ticket(site).auth_url.replace(hosts[site],"https://cosmicapi.cn"),
  })) {
    test(site+" rejects noncanonical "+key+" before IPC I/O", async () => {
      assert.equal(readLoginLaunch(bad), null);
      let requested=false;
      await assert.rejects(authorizeDesktopLogin(bad,19841,()=>true,async()=>{requested=true;}));
      assert.equal(requested,false);
      const t = fixture({accountOAuthStart:async()=>({...flow,auth_url:bad})},{site});
      await assert.rejects(t.login(), /Invalid login link/);
      assert.ok(!t.seen.some(i => i.startsWith("open:")));
    });
  }
  for (const bad of [agi.replace("="+site,"="+other), agi.replace(state,"B".repeat(43)), ticket(other).auth_url]) {
    test(site+" refuses different flow "+(bad.includes("/sign-in")?"legacy":bad.includes("=global#")&&site==="cn"||bad.includes("=cn#")&&site==="global"?"site":"state"),async()=>{
      const t=fixture({accountOAuthStart:async()=>({...flow,auth_url:bad})},{site});
      await assert.rejects(t.login(),/Invalid login link/);
      assert.deepEqual(t.seen.filter(x=>x.startsWith("open:")),[]);
    });
  }
  for (const [kind, url] of [["direct", agi],["legacy", ticket(site).auth_url]]) {
    test(site+" desktop IPC validates "+kind+" against the gateway", async () => {
      const calls=[];
      const req = async (endpoint, params) => {
        calls.push({endpoint,params});
        return Response.json({status:"pending",launch_allowed:true});
      };
      assert.equal(await authorizeDesktopLogin(url,19841,()=>true,req),url);
      assert.equal(calls.length,1);
      assert.equal(calls[0].endpoint,"http://127.0.0.1:19841/api/account/oauth/status");
      const args=calls[0].params;
      assert.deepEqual(JSON.parse(args.body),{state,launch_url:url});
      assert.equal(args.method,"POST"); assert.equal(args.redirect,"error"); assert.equal(args.credentials,"omit");
      for (const port of [0,-1,19841.5,"19841",65536]) await assert.rejects(authorizeDesktopLogin(url,port,()=>true,req));
      await assert.rejects(authorizeDesktopLogin(url,19841,()=>false,req));
      assert.equal(calls.length,1);
      let trusted=true;
      await assert.rejects(authorizeDesktopLogin(url,19841,()=>trusted,async(...args)=>{trusted=false;return req(...args);}));
      for (const result of [{status:"pending"}, {status:"pending",launch_allowed:false}, {status:"pending",launch_allowed:"true"},
          {status:"complete",launch_allowed:true},{status:"expired"},{status:"failed"},{},null]) {
        await assert.rejects(authorizeDesktopLogin(url,19841,()=>true,async()=>Response.json(result)));
      }
      await assert.rejects(authorizeDesktopLogin(url,19841,()=>true,async()=>Response.json({status:"pending",launch_allowed:true},{status:403})));
      await assert.rejects(authorizeDesktopLogin(url,19841,()=>true,async()=>{throw Error("private");}), e=>!String(e).includes("private"));
    });
  }
}

for (const site of ["global","cn"]) test(site+" keeps the same AGI request after an extended poll outage", async ctx=>{
  const now = 1700000000000;
  ctx.mock.timers.enable({apis:["Date"],now});
  let polls = 0, starts = 0;
  const t=fixture({
    async accountOAuthStart(s) {
      starts++;
      return {...ticket(s), auth_url:"https://cosmicagi.cn/connect/desktop?site="+s+"#"+state, expires_at:now/1000+299};
    },
    async accountOAuthStatus(id) {
      assert.equal(id,state);
      polls++;
      if (polls === 1) throw Error("offline");
      if (polls === 2) throw fault(504);
      if (polls === 3) throw fault(429);
      if (polls === 4) throw fault(503);
      return {status: polls === 5 ? "pending" : "complete"};
    }
  },{site,async delay(ms){ctx.mock.timers.tick(polls === 0 ? 181000 : ms);}});
  assert.equal(await t.login(),site);
  assert.deepEqual([starts,polls],[1,6]);
  assert.deepEqual(t.seen,["connecting","open:https://cosmicagi.cn","waiting"]);
});
test("unavailable local service retries only to the issuer deadline",async ctx=>{
  const now = 1700000000000;
  ctx.mock.timers.enable({apis:["Date"],now});
  let n=0;
  const t=fixture({async accountOAuthStatus(){n++;throw fault(503);}},
    {async delay(ms){ctx.mock.timers.tick(ms);}});
  await assert.rejects(t.login(),/local sign-in service/);
  assert.equal(Date.now()-now,200000);
  assert.ok(n>3 && n<100);
  assert.equal(t.seen.filter(x=>x==="cancel").length,1);
});
test("resume after expiry never polls or accepts a stale result",async ctx=>{
  ctx.mock.timers.enable({apis:["Date"],now:1700000000000});
  const t=fixture({}, {async delay(){ctx.mock.timers.tick(201000);}});
  await assert.rejects(t.login(),/expired/);
  assert.ok(!t.seen.includes("check"));
  assert.equal(t.seen.at(-1),"cancel");
});
for (const code of [400,401,403,404,409,410,451]) test("stop on explicit HTTP "+code,async()=>{
  let calls=0;
  const t=fixture({async accountOAuthStatus(){calls++;throw fault(code);}});
  await assert.rejects(t.login(),e=>!String(e).includes("do not expose"));
  assert.equal(calls,1);
  assert.deepEqual(t.seen,["connecting","start:cn","open:"+hosts.cn,"waiting","cancel"]);
});
test("authoritative denial after a transient error does not restart authorization",async()=>{
  let polls=0;
  const t=fixture({async accountOAuthStatus(){if (++polls===1) throw fault(503);return {status:"failed",reason:"denied"};}});
  await assert.rejects(t.login(), /declined/);
  assert.equal(polls,2);
  assert.equal(t.seen.at(-1),"cancel");
});
test("cancel while retrying never issues another poll",async()=>{
  let polls=0;
  const t=fixture({async accountOAuthStatus(){polls++;throw fault(502);}},
    {async delay(){if (polls===1)t.control.abort();}});
  assert.equal(await t.login(),undefined);
  assert.equal(polls,1);
  assert.equal(t.seen.filter(x=>x==="cancel").length,1);
});
test("a rejected grant must not retry a transient-looking HTTP code",async()=>{
  let polls=0;
  const t=fixture({async accountOAuthStatus(){polls++;throw fault(502,"denied");}});
  await assert.rejects(t.login(), /declined/);
  assert.equal(polls,1);
});
test("malformed status never authorizes",async()=>{
  let n=0;
  const t=fixture({async accountOAuthStatus(){return {status:++n===1?"unknown":"complete"};}});
  await assert.rejects(t.login(), /not completed/);
  assert.equal(n,1);
});
test("a status response arriving after expiry cannot complete login",async ctx=>{
  ctx.mock.timers.enable({apis:["Date"],now:1700000000000});
  const t=fixture({async accountOAuthStatus(){ctx.mock.timers.tick(201000);return {status:"complete"};}});
  await assert.rejects(t.login(),/expired/);
  assert.equal(t.seen.at(-1),"cancel");
});
test("poll cancellation reaches an in-flight fetch signal",async()=>{
  let aborted = false;
  const t=fixture({async accountOAuthStatus(_,signal){
    t.control.abort();
    aborted = signal.aborted;
    throw fault(503);
  }});
  assert.equal(await t.login(),undefined);
  assert.equal(aborted,true);
  assert.equal(t.seen.filter(x=>x==="cancel").length,1);
});
test("real pending wait is cleared immediately on cancellation", {timeout:2000},async ctx=>{
  ctx.mock.timers.enable({apis:["Date","setTimeout"],now:1700000000000});
  const t=fixture({}, {delay:undefined});
  const pending=t.login();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(t.seen.at(-1),"waiting");
  t.control.abort();
  assert.equal(await pending,undefined);
  assert.deepEqual(t.seen,["connecting","start:cn","open:"+hosts.cn,"waiting","cancel"]);
});
