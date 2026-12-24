'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const path = require('node:path');
const fs = require('node:fs');
const { checkWorker } = require('./worker.cjs');
const pin = 'A'.repeat(64);
const selector = 'B'.repeat(40);
const env = { COSMIC_WIN_CERT_SHA256: pin };
const good = { visible:1, matched:1, valid:1, connected:1, trusted:1, selector };
const check = (patch, envPatch) => checkWorker('win32', { ...env, ...envPatch }, () => ({ ...good, ...patch }));
test('accept only an independently pinned visible signer, including a virtual smart card', () => {
  assert.deepEqual(check({}, { COSMIC_WIN_CERT_SHA256:pin.toLowerCase() }), {mode:'store', pin, selector});
});
test('never infer a pin from a local certificate', () => {
  assert.throws(() => check({}, { COSMIC_WIN_CERT_SHA256:'' }), /independently verified/);
});
for (const [name, patch, reason] of [
  ['unconnected card', { visible:0 }, /No code signing/],
  ['other signer', { matched:0 }, /approved publisher/],
  ['expired certificate', { valid:0 }, /expired/],
  ['missing key provider', { connected:0 }, /private key/],
  ['chain or revocation failure', { trusted:0 }, /chain/],
  ['ambiguous certificate', { trusted:2 }, /unique/],
  ['missing selector', { selector:'' }, /unique/],
]) test('reject ' + name, () => assert.throws(() => check(patch), reason));
test('reject conflicting selector and store result', () => {
  assert.throws(() => check({}, { WIN_CERT_THUMBPRINT:'C'.repeat(40) }), /unique/);
});
test('offline builds cannot skip timestamping', () => {
  assert.throws(() => check({}, { ELECTRON_BUILDER_OFFLINE:'true' }), /timestamp/);
});
test('no selecting a second credential source', () => {
  assert.throws(() => check({}, { WIN_CSC_LINK:'fixture', WIN_CERT_THUMBPRINT:selector }), /Ambiguous/);
});
test('legacy external signing mode never discloses the configured link', () => {
  assert.deepEqual(check({}, { WIN_CSC_LINK:'fixture' }), {mode:'external',pin});
});
test('installed SignTool manager builds a single SHA-256 signature and RFC 3161 timestamp with store identity', () => {
  const root = path.resolve(__dirname, '../..');
  const pkg = require(path.join(root,'package.json'));
  const cfg = pkg.build?.win ? pkg.build : require('yaml').parse(fs.readFileSync(path.join(root,'electron-builder.yml'),'utf8'));
  assert.equal(cfg.win.forceCodeSigning,true);
  assert.equal(cfg.win.verifyUpdateCodeSignature,true);
  const options = cfg.win.signtoolOptions;
  assert.deepEqual(options.signingHashAlgorithms,['sha256']);
  assert.equal(options.rfc3161TimeStampServer,'http://timestamp.digicert.com');
  const eb = require.resolve('electron-builder/package.json',{ paths:[root] });
  const lib = require.resolve('app-builder-lib/package.json',{paths:[path.dirname(eb)]});
  const { WindowsSignToolManager } = require(path.join(path.dirname(lib),'out/codeSign/windowsSignToolManager.js'));
  const manager = Object.create(WindowsSignToolManager.prototype);
  Object.defineProperty(manager,'packager',{ value:{config:cfg} });
  const input = {path:'placeholder.exe',hash:options.signingHashAlgorithms[0],isNest:false,
    options:cfg.win,cscInfo:{store:'My',thumbprint:selector,isLocalMachineStore:false}};
  const args = manager.computeWindowsSignArgs(input,{toVmFile:value=>value});
  for (const [flag,value] of [['/sha1',selector],['/s','My'],['/fd','sha256'],['/td','sha256'],['/tr',options.rfc3161TimeStampServer]]) {
    assert.ok(args.includes(flag));assert.equal(args[args.indexOf(flag)+1],value);
  }
  for (const flag of ['/t','/as','/p','/f','/a']) assert.equal(args.includes(flag),false);
});
test('unified Windows release pipeline packs dir, invokes custom NSIS installer, and verifies both binaries', () => {
  const { buildUnifiedReleaseArgs, verifyPair } = require('./windows-release.cjs');
  const stage = '/tmp/stage-420';
  const info = { product: 'Cosmic Factory', installer: 'CosmicFactory-Windows-4.2.0-x64-Setup.exe' };
  const plan = buildUnifiedReleaseArgs('cli.js', stage, info, selector);
  assert.ok(plan.electronBuilderArgs.includes('--win') && plan.electronBuilderArgs.includes('dir'));
  assert.equal(plan.electronBuilderArgs.includes('nsis'), false);
  assert.ok(plan.installerScript.endsWith(path.join('installer', 'build-win-installer.mjs')));
  assert.ok(plan.installerArgs.includes('--skip-pack'));
  assert.ok(plan.installerArgs.includes(path.join(stage, info.installer)));
  const mainRec = { status: 'Valid', type: 'Authenticode', timestamped: true, certSha256: pin, product: 'Cosmic Factory', version: '4.2.0', fileVersion: '4.2.0', sha256: '1'.repeat(64), size: 100 };
  const setupRec = { ...mainRec, sha256: '2'.repeat(64), size: 200 };
  assert.ok(verifyPair(mainRec, setupRec, { ...info, pin, version: '4.2.0' }));
  assert.throws(() => verifyPair(mainRec, { ...setupRec, status: 'NotSigned' }, { ...info, pin, version: '4.2.0' }), /unsigned/);
});
