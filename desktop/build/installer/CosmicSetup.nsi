!include "LogicLib.nsh"
!include "FileFunc.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "4.2.0"
!endif
!ifndef OUT_FILE
  !define OUT_FILE "../../release/CosmicFactory-Windows-${APP_VERSION}-x64-Setup.exe"
!endif
!ifndef STAGE_DIR
  !define STAGE_DIR "../../release/.installer-stage"
!endif
!ifndef SEVENZIP_EXE
  !define SEVENZIP_EXE "../../node_modules/7zip-bin/win/x64/7za.exe"
!endif

Unicode True
Name "Cosmic Factory · 奇点工厂"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\Cosmic Factory"
RequestExecutionLevel user
SilentInstall silent
SetCompress off
BrandingText "奇点工厂 · Cosmic Factory ${APP_VERSION}"

Icon "../icon.ico"
UninstallIcon "../icon.ico"

VIProductVersion "${APP_VERSION}.0"
VIAddVersionKey "ProductName" "Cosmic Factory"
VIAddVersionKey "CompanyName" "CosmicAGI"
VIAddVersionKey "FileDescription" "奇点工厂 · Cosmic Factory ${APP_VERSION} Setup"
VIAddVersionKey "LegalCopyright" "Copyright (C) 2026 CosmicAGI"
VIAddVersionKey "FileVersion" "${APP_VERSION}"
VIAddVersionKey "ProductVersion" "${APP_VERSION}"

Section "Install"
  InitPluginsDir

  ; Stage fast lightweight UI & extractor + pre-compressed 7z app payload
  SetOutPath "$PLUGINSDIR"
  File "${SEVENZIP_EXE}"
  File "../../public/cosmic-logo.png"
  File "CosmicInstallerUI.ps1"
  File "${STAGE_DIR}/app-payload.7z"
  WriteUninstaller "$PLUGINSDIR\Uninstall Cosmic Factory.exe"

  ; Parse command line for explicit /S or --silent flag
  ${GetParameters} $R0
  StrCpy $R1 "0"
  ${GetOptions} $R0 "/S" $R2
  ${IfNot} ${Errors}
    StrCpy $R1 "1"
  ${EndIf}
  ${GetOptions} $R0 "--silent" $R2
  ${IfNot} ${Errors}
    StrCpy $R1 "1"
  ${EndIf}

  ; Prefer native 64-bit PowerShell via Sysnative when NSIS (32-bit) runs on 64-bit Windows
  StrCpy $R3 "$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
  ${IfNot} ${FileExists} "$R3"
    StrCpy $R3 "$SYSDIR\WindowsPowerShell\v1.0\powershell.exe"
  ${EndIf}
  ${IfNot} ${FileExists} "$R3"
    StrCpy $R3 "powershell.exe"
  ${EndIf}

  ${If} $R1 == "1"
    ; Silent automated upgrade/install mode (zero GUI, clean exit code)
    nsExec::Exec `"$R3" -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "$PLUGINSDIR\CosmicInstallerUI.ps1" -Silent -Payload "$PLUGINSDIR\app-payload.7z" -SevenZip "$PLUGINSDIR\7za.exe" -Logo "$PLUGINSDIR\cosmic-logo.png" -Uninstaller "$PLUGINSDIR\Uninstall Cosmic Factory.exe" -Version "${APP_VERSION}" -InstallDir "$INSTDIR"`
    Pop $0
    SetErrorLevel $0
  ${Else}
    ; Interactive Frameless Warm Alabaster WPF Installer (CREATE_NO_WINDOW = 0x08000000 -> zero console flash, full GUI!)
    StrCpy $R4 `"$R3" -NoProfile -ExecutionPolicy Bypass -STA -File "$PLUGINSDIR\CosmicInstallerUI.ps1" -Payload "$PLUGINSDIR\app-payload.7z" -SevenZip "$PLUGINSDIR\7za.exe" -Logo "$PLUGINSDIR\cosmic-logo.png" -Uninstaller "$PLUGINSDIR\Uninstall Cosmic Factory.exe" -Version "${APP_VERSION}" -InstallDir "$INSTDIR"`

    ; Allocate STARTUPINFOW (104 bytes on x64 / 68 bytes on x86; NSIS is 32-bit x86 -> 68 bytes) & PROCESS_INFORMATION (16 bytes)
    System::Call '*(i 68, p 0, p 0, p 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, &i2 0, &i2 0, p 0, p 0, p 0, p 0) p.r1'
    System::Call '*(p 0, p 0, i 0, i 0) p.r2'
    System::Call 'kernel32::CreateProcessW(p 0, w r14, p 0, p 0, i 0, i 0x08000000, p 0, w "$PLUGINSDIR", p r1, p r2) i.r3'
    ${If} $3 != 0
      System::Call '*$2(p.r4, p.r5, i, i)'
      System::Call 'kernel32::WaitForSingleObject(p r4, i -1)'
      System::Call 'kernel32::GetExitCodeProcess(p r4, *i.r6)'
      System::Call 'kernel32::CloseHandle(p r4)'
      System::Call 'kernel32::CloseHandle(p r5)'
      SetErrorLevel $6
    ${Else}
      ; Safe fallback if CreateProcessW ever fails
      ExecWait `$R4` $6
      SetErrorLevel $6
    ${EndIf}
    System::Free $1
    System::Free $2
  ${EndIf}
SectionEnd

Section "Uninstall"
  ; Stop running Cosmic Factory & legacy application + tracked backend worker processes cleanly
  nsExec::Exec 'taskkill /F /IM "Cosmic vLLM.exe"'
  nsExec::Exec 'taskkill /F /IM "CosmicVLLM.exe"'
  nsExec::Exec 'taskkill /F /IM "Cosmic Factory.exe"'
  StrCpy $R3 "$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
  ${IfNot} ${FileExists} "$R3"
    StrCpy $R3 "$SYSDIR\WindowsPowerShell\v1.0\powershell.exe"
  ${EndIf}
  ${IfNot} ${FileExists} "$R3"
    StrCpy $R3 "powershell.exe"
  ${EndIf}
  nsExec::Exec `"$R3" -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $$_.ExecutablePath -and $$_.ExecutablePath.StartsWith('$INSTDIR', [System.StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { Stop-Process -Id $$_.ProcessId -Force -ErrorAction SilentlyContinue }"`
  Sleep 500

  ; Remove Desktop & Start Menu shortcuts (current & legacy)
  Delete "$DESKTOP\奇点工厂.lnk"
  Delete "$DESKTOP\Cosmic Factory.lnk"
  Delete "$DESKTOP\Cosmic vLLM.lnk"
  Delete "$DESKTOP\CosmicVLLM.lnk"
  Delete "$SMPROGRAMS\奇点工厂.lnk"
  Delete "$SMPROGRAMS\Cosmic Factory.lnk"
  Delete "$SMPROGRAMS\Cosmic vLLM.lnk"
  Delete "$SMPROGRAMS\CosmicVLLM.lnk"

  ; Remove Registry Uninstall Entry
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ai.cosmic.vllm"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\ai.cosmic.factory"

  ; Remove Installed Application Files
  RMDir /r "$INSTDIR"
SectionEnd
