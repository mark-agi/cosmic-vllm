'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

function certificateStore(env) {
  const root = env.SystemRoot;
  if (!root || !path.win32.isAbsolute(root)) throw Error('Windows system directory missing.');
  const ps = path.join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
  const source = fs.readFileSync(path.join(__dirname, 'worker.ps1'), 'utf8');
  try {
    return JSON.parse(execFileSync(ps, ['-NoProfile','-NonInteractive','-Command',source], {
      stdio: ['ignore','pipe','pipe'], encoding: 'utf8', timeout: 60000,
      env: { SystemRoot: root, windir: root, USERPROFILE: env.USERPROFILE, TEMP: env.TEMP,
        TMP: env.TMP, LOCALAPPDATA: env.LOCALAPPDATA, APPDATA: env.APPDATA, ProgramData: env.ProgramData,
        COSMIC_WIN_CERT_SHA256: env.COSMIC_WIN_CERT_SHA256, WIN_CERT_THUMBPRINT: env.WIN_CERT_THUMBPRINT }
    }).replace(/^\uFEFF/,'').trim());
  } catch {
    throw Error('Cannot inspect Windows certificate stores. Check PowerShell and access under this Windows account.');
  }
}

function checkWorker(platform, env, scan = certificateStore) {
  if (platform !== 'win32') throw Error('Run on the Windows signing worker.');
  if (env.ELECTRON_BUILDER_OFFLINE === 'true') throw Error('Offline mode blocks the required RFC 3161 timestamp.');
  const pin = (env.COSMIC_WIN_CERT_SHA256 || '').trim().toUpperCase();
  const requested = (env.WIN_CERT_THUMBPRINT || '').trim().toUpperCase();
  const file = Boolean((env.WIN_CSC_LINK || env.CSC_LINK || '').trim());
  if (requested && !/^[0-9A-F]{40}$/.test(requested)) throw Error('Invalid Windows certificate store selector.');
  if (requested && file) throw Error('Ambiguous signing credentials.');
  if (env.WIN_CSC_LINK && env.CSC_LINK && env.WIN_CSC_LINK !== env.CSC_LINK) throw Error('Ambiguous signing credentials.');
  const pinValid = /^[0-9A-F]{64}$/.test(pin);
  if (file) {
    if (!pinValid) throw Error('Missing or invalid protected publisher certificate SHA-256 pin.');
    return { mode:'external', pin };
  }
  const status = scan({ ...env, COSMIC_WIN_CERT_SHA256:pinValid ? pin : '', WIN_CERT_THUMBPRINT:requested });
  const failures = [];
  if (!(status.visible > 0)) failures.push('No code signing certificate. Connect SimplySign Desktop or your signing token under this Windows account.');
  if (!pinValid) failures.push('Set COSMIC_WIN_CERT_SHA256 from the independently verified publisher certificate.');
  if (failures.length) throw Error(failures.join(' '));
  if (!(status.matched > 0)) throw Error('The signing certificate does not match the approved publisher pin and selector.');
  if (!(status.valid > 0)) throw Error('Publisher certificate has expired or is not valid yet.');
  if (!(status.connected > 0)) throw Error('No matching private key provider. Reconnect SimplySign Desktop or your signing token.');
  if (!(status.trusted > 0)) throw Error('Publisher chain or online revocation check failed.');
  if (status.trusted !== 1 || !/^[0-9A-F]{40}$/i.test(status.selector || '') || (requested && status.selector.toUpperCase() !== requested)) {
    throw Error('A unique trusted signing identity is required.');
  }
  return {mode:'store',pin,selector:status.selector.toUpperCase()};
}

function prepareWorker() {
  const checked = checkWorker(process.platform, process.env);
  process.env.COSMIC_WIN_CERT_SHA256 = checked.pin;
  if (checked.mode === 'store') process.env.WIN_CERT_THUMBPRINT = checked.selector;
  console.log(checked.mode === 'store'
    ? 'Publisher pin, certificate store and chain checked. Key access is confirmed only by signing.'
    : 'External signing configuration present. Certificate and timestamp verification required after signing.');
}
module.exports = { checkWorker, prepareWorker };
