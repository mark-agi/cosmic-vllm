@echo off
setlocal
cd /d "%~dp0"
where node >nul 2>&1 || (echo Node.js is required. & exit /b 1)
where npm >nul 2>&1 || (echo npm is required. & exit /b 1)
if defined WIN_CSC_LINK goto external
if defined CSC_LINK goto external
if not defined COSMIC_WIN_CERT_SHA256 (
 echo Use the SHA-256 fingerprint of the approved publisher certificate. Never enter a password or private key.
 set /p "COSMIC_WIN_CERT_SHA256=Publisher certificate SHA-256: "
)
call npm run package:win
if errorlevel 1 goto failed
echo Verified output: release\windows-signed
exit /b 0
:external
echo This shortcut uses the Windows certificate store only. Resolve any configured file credentials before proceeding.
:failed
echo No new release was promoted.
pause
exit /b 1
