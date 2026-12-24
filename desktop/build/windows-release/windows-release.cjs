// Run on a trusted Windows build worker. Publish only release/windows-signed/.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { execFileSync } = require('node:child_process');
const sha = /^[a-f0-9]{64}$/i;
function check(ok, reason) { if (!ok) throw new Error(reason); }
function preflight(platform, env) {
  check(platform === 'win32', 'Windows release verification requires a Windows worker');
  check(typeof env.COSMIC_WIN_CERT_SHA256 === 'string' && sha.test(env.COSMIC_WIN_CERT_SHA256), 'Missing or invalid protected publisher certificate SHA-256 pin');
  const storeId = (env.WIN_CERT_THUMBPRINT || '').trim();
  const link = (env.WIN_CSC_LINK || env.CSC_LINK || '').trim();
  check(!storeId || /^[a-f0-9]{40}$/i.test(storeId), 'Invalid Windows certificate store selector');
  check(!(storeId && link), 'Ambiguous signing credentials');
  check(Boolean(storeId || link), 'Missing Windows signing credential');
  return env.COSMIC_WIN_CERT_SHA256.toUpperCase();
}
function validate(record, expected) {
  check(record && record.status === 'Valid' && record.type === 'Authenticode', 'Untrusted or unsigned executable');
  check(record.timestamped === true, 'Missing trusted timestamp');
  check(sha.test(expected.pin || '') && sha.test(record.certSha256 || '') && record.certSha256.toUpperCase() === expected.pin.toUpperCase(), 'Unexpected signing certificate');
  check(record.product === expected.product, 'Incorrect product identity');
  check(typeof expected.version === 'string' && /^\d+\.\d+\.\d+$/.test(expected.version), 'Invalid stable version');
  for (const v of [record.version,record.fileVersion]) check(v === expected.version || v === expected.version+'.0','Incorrect binary version');
  check(sha.test(record.sha256 || '') && Number.isSafeInteger(record.size) && record.size > 0, 'Missing executable digest or size');
  return record;
}
function verifyPair(main, setup, expected) {
  validate(main, expected);
  validate(setup, expected);
  check(main.sha256.toUpperCase() !== setup.sha256.toUpperCase(), 'Expected distinct program and installer');
  return { main, setup };
}
function inspect(file) {
  check(fs.lstatSync(file).isFile(), 'Expected a regular binary');
  const systemRoot=process.env.SystemRoot;
  check(systemRoot && path.isAbsolute(systemRoot), 'Missing Windows system directory');
  const reader=fs.readFileSync(path.join(__dirname,'verify.ps1'),'utf8');
  const cmd=path.join(systemRoot,'System32','WindowsPowerShell','v1.0','powershell.exe');
  const input=execFileSync(cmd,['-NoProfile','-NonInteractive','-Command',reader],{
    encoding:'utf8', timeout:120000,
    env:{SystemRoot:systemRoot,windir:systemRoot,USERPROFILE:process.env.USERPROFILE,TEMP:process.env.TEMP,TMP:process.env.TMP,COSMIC_VERIFY_FILE:file}
  });
  return JSON.parse(input.replace(/^\uFEFF/,'').trim());
}
function readDigest(file) {
  return createHash('sha256').update(fs.readFileSync(file)).digest('hex').toUpperCase();
}
function promote(stage, dest, cfg, inspectFile = inspect) {
  check(!fs.existsSync(dest),'Verified destination already exists');
  const exe=path.join(stage,'win-unpacked',cfg.product+'.exe');
  const installer=path.join(stage,cfg.installer);
  check(fs.lstatSync(stage).isDirectory() && fs.lstatSync(path.dirname(exe)).isDirectory(), 'Unexpected staging directory');
  const roots=fs.readdirSync(stage).filter(name=>/\.exe$/i.test(name));
  check(roots.length===1 && roots[0]===cfg.installer,'Missing or ambiguous Windows installer');
  const proof=verifyPair(inspectFile(exe),inspectFile(installer),cfg);
  check(readDigest(exe)===proof.main.sha256.toUpperCase() && readDigest(installer)===proof.setup.sha256.toUpperCase(),'Binary changed after inspection');
  fs.writeFileSync(path.join(stage,'windows-verified.json'),JSON.stringify({verifiedAt:new Date().toISOString(),installer:cfg.installer,...proof},null,2),{flag:'wx'});
  fs.renameSync(stage,dest);
}
function buildUnifiedReleaseArgs(cli, stage, info, selector) {
  const metadata = info.product === 'Cosmic Bots'
    ? ['--config.extraMetadata.description=Cosmic Bots - your local-first AI agent team.']
    : [];
  if (selector) metadata.push('--config.win.signtoolOptions.certificateSha1=' + selector);
  return {
    electronBuilderArgs: [cli, ...metadata, '--win', 'dir', '--x64', '--publish', 'never', '--config.directories.output=' + stage],
    installerScript: path.resolve(__dirname, '../installer/build-win-installer.mjs'),
    installerArgs: [
      '--skip-build',
      '--skip-pack',
      '--unpacked-dir', path.join(stage, 'win-unpacked'),
      '--stage-dir', path.join(stage, '.installer-stage'),
      '--out-file', path.join(stage, info.installer),
    ],
  };
}
async function signWindowsExecutable(root, filePath, selector) {
  const eb = require.resolve('electron-builder/package.json', { paths: [root] });
  const libDir = path.dirname(require.resolve('app-builder-lib/package.json', { paths: [path.dirname(eb)] }));
  const { Packager } = require(path.join(libDir, 'out/index.js'));
  const { AppInfo } = require(path.join(libDir, 'out/appInfo.js'));
  const { WinPackager } = require(path.join(libDir, 'out/winPackager.js'));
  const pkgJson = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8'));
  const winCfg = { ...(pkgJson.build?.win || {}) };
  if (selector) {
    winCfg.signtoolOptions = { ...(winCfg.signtoolOptions || {}), certificateSha1: selector };
  }
  const packager = new Packager({ projectDir: root, config: { ...pkgJson.build, win: winCfg } });
  await packager.validateConfig();
  packager._appInfo = new AppInfo(packager, null);
  const winPackager = new WinPackager(packager);
  const signed = await winPackager._sign(filePath);
  check(signed, 'Failed to Authenticode-sign Windows installer executable');
  return signed;
}
async function run() {
  const pin=preflight(process.platform,process.env);
  const root=process.cwd();
  const pkg=JSON.parse(fs.readFileSync(path.join(root,'package.json'),'utf8'));
  const version=pkg.version;
  check(/^\d+\.\d+\.\d+$/.test(version),'Expected a stable release version');
  const info={product:'Cosmic Factory',installer:'CosmicFactory-Windows-'+version+'-x64-Setup.exe'};
  const output=path.join(root,'release');
  fs.mkdirSync(output,{recursive:true});
  check(fs.lstatSync(output).isDirectory(),'Unexpected release directory');
  const dest=path.join(output,'windows-signed');
  check(!fs.existsSync(dest),'Use a fresh Windows release directory');
  const stage=fs.mkdtempSync(path.join(output,'.windows-staging-'));
  let complete=false;
  try {
    const packagePath=require.resolve('electron-builder/package.json',{paths:[root]});
    const cli=path.join(path.dirname(packagePath),require(packagePath).bin['electron-builder']);
    const selector = (process.env.WIN_CERT_THUMBPRINT || '').trim();
    const plan = buildUnifiedReleaseArgs(cli, stage, info, selector);
    execFileSync(process.execPath, plan.electronBuilderArgs, { cwd: root, stdio: 'inherit' });
    execFileSync(process.execPath, [plan.installerScript, ...plan.installerArgs], {
      cwd: root,
      stdio: 'inherit',
      env: { ...process.env, COSMIC_SIGNED_STAGE: '1' },
    });
    const installerPath = path.join(stage, info.installer);
    await signWindowsExecutable(root, installerPath, selector);
    promote(stage,dest,{...info,pin,version});
    complete=true;
    console.log('Verified Windows release:',dest);
  } finally {
    if (!complete) fs.rmSync(stage,{recursive:true,force:true});
  }
}
if (require.main===module) {
  (async () => {
    try {
      const option = process.argv[2];
      if (option && option !== '--preflight') throw new Error('Unknown signing option.');
      require('./worker.cjs').prepareWorker();
      if (option === '--preflight') preflight(process.platform,process.env);
      else await run();
    } catch (error) {
      console.error(error.code || error.status || error.signal
        ? 'Windows signing or packaging failed. No release was promoted.'
        : error.message);
      process.exitCode = 1;
    }
  })();
}
module.exports={preflight,validate,verifyPair,promote,buildUnifiedReleaseArgs,signWindowsExecutable};
