import test from "node:test";
import assert from "node:assert/strict";
import { ownedGateway, chooseGatewayPort } from "../electron/gateway-start.ts";

test("a running older or separate gateway must never receive this window's requests", () => {
  const launch = "a".repeat(32);
  const health = { ok: true, product: "CosmicVLLM", version: "4.1.5", desktop_launch_id: launch };
  assert(ownedGateway(health,"4.1.5",launch));
  for (const other of [null, {}, {...health,version:"4.0.1"}, {...health,ok:false},
    {...health,desktop_launch_id:undefined}, {...health,desktop_launch_id:"b".repeat(32)}, {...health, product:"Other"}]) {
    assert.equal(ownedGateway(other, "4.1.5",launch),false);
  }
});

test("skip the existing gateway and never fall back to a busy or invalid port", async () => {
  const seen=[];
  assert.equal(await chooseGatewayPort(1234, async p=>{ seen.push(p);return p===1236; }),1236);
  assert.deepEqual(seen,[1234,1235,1236]);
  for (const port of [0,65536,NaN,1.2]) await assert.rejects(chooseGatewayPort(port,async()=>true));
  await assert.rejects(chooseGatewayPort(65534,async()=>false));
});
