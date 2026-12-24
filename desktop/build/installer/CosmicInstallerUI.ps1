param(
  [string]$Payload = "",
  [string]$SevenZip = "",
  [string]$Logo = "",
  [string]$Uninstaller = "",
  [string]$Version = "4.2.0",
  [string]$InstallDir = "",
  [switch]$Silent,
  [switch]$LaunchAfterSilent
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
  $InstallDir = Join-Path $env:LOCALAPPDATA "Programs\Cosmic Factory"
}

function Stop-CosmicProcesses {
  param([scriptblock]$LogFn, [string]$TargetDir = $InstallDir)
  if ($LogFn) { & $LogFn "检查并关闭正在运行的旧版 奇点工厂 进程..." }
  $names = @("Cosmic Factory", "CosmicVLLM")
  foreach ($n in $names) {
    Get-Process -Name $n -ErrorAction SilentlyContinue | ForEach-Object {
      try { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue } catch {}
    }
  }
  try {
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | ForEach-Object {
      if ($_.ProcessId -eq $PID) { return }
      $inTarget = ($TargetDir -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($TargetDir, [System.StringComparison]::OrdinalIgnoreCase))
      $inLegacyDir = ($_.ExecutablePath -and $_.ExecutablePath -like "*\Programs\Cosmic*\*.exe" -and $_.Name -notlike "*Bots*")
      $isWorker = ($_.CommandLine -and $_.CommandLine -match 'cosmicvllm' -and $_.Name -match 'python|node|electron')
      if ($inTarget -or $inLegacyDir -or $isWorker) {
        try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {}
      }
    }
  } catch {}
  Start-Sleep -Milliseconds 600
}

function Get-HardwareSummary {
  $gpuName = "标准本地推理环境"
  $gpuShort = "CPU / 通用显卡"
  $vramGb = 0
  $driver = ""
  $ramGb = 16
  $hasNvidia = $false

  try {
    $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
    if ($cs -and $cs.TotalPhysicalMemory) {
      $ramGb = [math]::Round($cs.TotalPhysicalMemory / 1GB)
    }
  } catch {}

  try {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "nvidia-smi.exe"
    $psi.Arguments = "--query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    if ($p.WaitForExit(3500)) {
      $out = $p.StandardOutput.ReadToEnd().Trim()
      if ($out) {
        $firstLine = ($out -split "`r?`n")[0].Trim()
        $parts = $firstLine -split ","
        if ($parts.Length -ge 3) {
          $gpuName = $parts[0].Trim()
          $vramGb = [math]::Round(([double]$parts[1].Trim()) / 1024.0)
          $driver = $parts[2].Trim()
          $hasNvidia = $true
          $gpuShort = ($gpuName -replace "^NVIDIA\s+(GeForce\s+)?", "").Trim()
          if ($gpuShort.Length -gt 18) { $gpuShort = $gpuShort.Substring(0, 18) }
        }
      }
    } else {
      try { $p.Kill() } catch {}
    }
  } catch {}

  if ($hasNvidia) {
    $detail = "${vramGb} GB 显存 · ${ramGb} GB 内存 · 驱动 ${driver}"
    $badge = "✓ 硬件就绪"
    $accelShort = "$gpuShort · CUDA"
  } else {
    $detail = "${ramGb} GB 系统内存 · 自动兼容本地 CPU/GPU 运行"
    $badge = "✓ 环境就绪"
    $accelShort = "本地通用加速"
  }

  return @{
    GpuName    = $gpuName
    Detail     = $detail
    Badge      = $badge
    AccelShort = $accelShort
    HasNvidia  = $hasNvidia
  }
}

function Get-DiskSpaceLabel([string]$PathStr) {
  try {
    $root = [System.IO.Path]::GetPathRoot($PathStr)
    if (-not $root) { $root = "C:\" }
    $di = New-Object System.IO.DriveInfo($root)
    $freeGb = [math]::Round($di.AvailableFreeSpace / 1GB, 1)
    return "目标磁盘可用 ${freeGb} GB · 预计占用约 320 MB"
  } catch {
    return "无需管理员权限 · 预计占用约 320 MB"
  }
}

function Create-Shortcut([string]$ShortcutPath, [string]$TargetPath, [string]$WorkDir, [string]$Desc) {
  $wsh = New-Object -ComObject WScript.Shell
  $sc = $wsh.CreateShortcut($ShortcutPath)
  $sc.TargetPath = $TargetPath
  $sc.WorkingDirectory = $WorkDir
  $sc.IconLocation = "$TargetPath,0"
  $sc.Description = $Desc
  $sc.Save()
}

function Register-InstallArtifacts {
  param(
    [string]$TargetDir,
    [string]$VersionStr,
    [string]$UninstSource,
    [bool]$MakeDesktop,
    [bool]$MakeStartMenu,
    [scriptblock]$LogFn
  )
  $exePath = Join-Path $TargetDir "Cosmic Factory.exe"
  if (-not (Test-Path $exePath)) {
    $alt = Get-ChildItem -Path $TargetDir -Filter "*.exe" -File | Where-Object { $_.Name -notmatch "Uninstall|elevate|7za" } | Select-Object -First 1
    if ($alt) { $exePath = $alt.FullName }
  }

  $uninstDst = Join-Path $TargetDir "Uninstall Cosmic Factory.exe"
  if ($UninstSource -and (Test-Path $UninstSource)) {
    Copy-Item -Path $UninstSource -Destination $uninstDst -Force
  }

  $desktopDir = [Environment]::GetFolderPath("Desktop")
  $startPrograms = [Environment]::GetFolderPath("Programs")

  # Remove stale legacy shortcuts so users never see duplicate desktop icons
  foreach ($stale in @(
    (Join-Path $desktopDir "CosmicVLLM.lnk"),
    (Join-Path $desktopDir "Cosmic Factory.lnk"),
    (Join-Path $startPrograms "CosmicVLLM.lnk"),
    (Join-Path $startPrograms "Cosmic Factory.lnk")
  )) {
    if (Test-Path $stale) { Remove-Item -Path $stale -Force -ErrorAction SilentlyContinue }
  }

  if ($MakeDesktop) {
    if ($LogFn) { & $LogFn "创建桌面快捷方式 奇点工厂.lnk" }
    Create-Shortcut (Join-Path $desktopDir "奇点工厂.lnk") $exePath $TargetDir "奇点工厂 · Cosmic Factory 本地大模型工作台"
  }
  if ($MakeStartMenu) {
    if ($LogFn) { & $LogFn "添加开始菜单入口 奇点工厂.lnk" }
    Create-Shortcut (Join-Path $startPrograms "奇点工厂.lnk") $exePath $TargetDir "奇点工厂 · Cosmic Factory 本地大模型工作台"
  }

  if ($LogFn) { & $LogFn "写入系统应用与卸载注册信息..." }
  $regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\ai.cosmic.vllm"
  New-Item -Path $regPath -Force | Out-Null
  Set-ItemProperty -Path $regPath -Name "DisplayName" -Value "奇点工厂 · Cosmic Factory"
  Set-ItemProperty -Path $regPath -Name "DisplayVersion" -Value $VersionStr
  Set-ItemProperty -Path $regPath -Name "Publisher" -Value "CosmicAGI"
  Set-ItemProperty -Path $regPath -Name "InstallLocation" -Value $TargetDir
  Set-ItemProperty -Path $regPath -Name "DisplayIcon" -Value "$exePath,0"
  if (Test-Path $uninstDst) {
    Set-ItemProperty -Path $regPath -Name "UninstallString" -Value "`"$uninstDst`""
    Set-ItemProperty -Path $regPath -Name "QuietUninstallString" -Value "`"$uninstDst`" /S"
  }
  Set-ItemProperty -Path $regPath -Name "NoModify" -Value 1 -Type DWord
  Set-ItemProperty -Path $regPath -Name "NoRepair" -Value 1 -Type DWord
  Set-ItemProperty -Path $regPath -Name "EstimatedSize" -Value 320000 -Type DWord

  # Remove old legacy CosmicVLLM uninstall key if present so Apps & Features has one clean entry
  $oldReg = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\5d1e5b41-7084-51a2-99ea-6520e3745155"
  if (Test-Path $oldReg) { Remove-Item -Path $oldReg -Recurse -Force -ErrorAction SilentlyContinue }

  return $exePath
}

# ============================================================================
# SILENT MODE (/S) — Headless Clean Install / Upgrade
# ============================================================================
if ($Silent) {
  Stop-CosmicProcesses $null
  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $SevenZip
  $psi.Arguments = "x -y -o`"$InstallDir`" `"$Payload`""
  $psi.UseShellExecute = $false
  $psi.CreateNoWindow = $true
  $p = [System.Diagnostics.Process]::Start($psi)
  $p.WaitForExit()
  if ($p.ExitCode -ne 0) { exit $p.ExitCode }
  $exe = Register-InstallArtifacts -TargetDir $InstallDir -VersionStr $Version -UninstSource $Uninstaller -MakeDesktop $true -MakeStartMenu $true -LogFn $null
  if ($LaunchAfterSilent -and (Test-Path $exe)) {
    Start-Process -FilePath $exe -WorkingDirectory $InstallDir
  }
  exit 0
}

# ============================================================================
# INTERACTIVE FRAMELESS WARM ALABASTER WPF WIZARD
# ============================================================================
# Enable Per-Monitor DPI awareness BEFORE WPF / WinForms initializes so the installer
# renders razor-sharp on 125% / 150% / 200% Windows HiDPI displays.
try {
  Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class CosmicDpiNative {
  [DllImport("user32.dll")]
  public static extern bool SetProcessDpiAwarenessContext(IntPtr dpiContext);
  [DllImport("shcore.dll")]
  public static extern int SetProcessDpiAwareness(int value);
  [DllImport("user32.dll")]
  public static extern bool SetProcessDPIAware();
  public static void EnablePerMonitorDpi() {
    try {
      if (SetProcessDpiAwarenessContext(new IntPtr(-4))) return;
    } catch {}
    try {
      if (SetProcessDpiAwarenessContext(new IntPtr(-3))) return;
    } catch {}
    try {
      if (SetProcessDpiAwareness(2) == 0) return;
    } catch {}
    try {
      SetProcessDPIAware();
    } catch {}
  }
}
"@ -ErrorAction SilentlyContinue
  [CosmicDpiNative]::EnablePerMonitorDpi()
} catch {}

Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName System.Windows.Forms

$hw = Get-HardwareSummary

[xml]$xaml = @"
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="奇点工厂 · Cosmic Factory 安装向导"
        Width="884" Height="568"
        WindowStyle="None"
        AllowsTransparency="True"
        Background="Transparent"
        ResizeMode="NoResize"
        WindowStartupLocation="CenterScreen"
        SnapsToDevicePixels="True"
        UseLayoutRounding="True"
        TextOptions.TextFormattingMode="Display"
        TextOptions.TextRenderingMode="ClearType">

  <Window.Resources>
    <Style x:Key="WinCtrlBtn" TargetType="Button">
      <Setter Property="Width" Value="30"/>
      <Setter Property="Height" Value="28"/>
      <Setter Property="Background" Value="Transparent"/>
      <Setter Property="BorderThickness" Value="0"/>
      <Setter Property="Foreground" Value="#7A766D"/>
      <Setter Property="FontSize" Value="13"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" CornerRadius="7">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="Background" Value="#ECE8DE"/>
                <Setter Property="Foreground" Value="#191815"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="PrimaryBtn" TargetType="Button">
      <Setter Property="Height" Value="38"/>
      <Setter Property="Padding" Value="22,0"/>
      <Setter Property="Background" Value="#191815"/>
      <Setter Property="Foreground" Value="#FAF9F5"/>
      <Setter Property="FontFamily" Value="Microsoft YaHei UI, Segoe UI"/>
      <Setter Property="FontSize" Value="13"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="BorderThickness" Value="0"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" CornerRadius="9" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="Background" Value="#2D2B26"/>
              </Trigger>
              <Trigger Property="IsPressed" Value="True">
                <Setter TargetName="bd" Property="Background" Value="#0F0E0C"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter TargetName="bd" Property="Background" Value="#E8E4DA"/>
                <Setter Property="Foreground" Value="#8F8B81"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="GhostBtn" TargetType="Button">
      <Setter Property="Height" Value="38"/>
      <Setter Property="Padding" Value="16,0"/>
      <Setter Property="Background" Value="#FFFFFF"/>
      <Setter Property="Foreground" Value="#3D3A34"/>
      <Setter Property="FontFamily" Value="Microsoft YaHei UI, Segoe UI"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="FontWeight" Value="Medium"/>
      <Setter Property="BorderBrush" Value="#DDD8CC"/>
      <Setter Property="BorderThickness" Value="1"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="bd" Background="{TemplateBinding Background}" BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="{TemplateBinding BorderThickness}" CornerRadius="9" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="bd" Property="Background" Value="#F3F1EA"/>
                <Setter TargetName="bd" Property="BorderBrush" Value="#CFC9BA"/>
              </Trigger>
              <Trigger Property="IsEnabled" Value="False">
                <Setter Property="Opacity" Value="0.5"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>

    <Style x:Key="WarmCheckBox" TargetType="CheckBox">
      <Setter Property="Foreground" Value="#3D3A34"/>
      <Setter Property="FontFamily" Value="Microsoft YaHei UI, Segoe UI"/>
      <Setter Property="FontSize" Value="12.5"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="CheckBox">
            <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
              <Border x:Name="box" Width="17" Height="17" CornerRadius="5" Background="#FFFFFF" BorderBrush="#CFC9BA" BorderThickness="1" Margin="0,0,8,0">
                <Path x:Name="checkMark" Data="M 3.5,8.5 L 7,12 L 13,5" Stroke="#FAF9F5" StrokeThickness="2" StrokeStartLineCap="Round" StrokeEndLineCap="Round" StrokeLineJoin="Round" Visibility="Collapsed"/>
              </Border>
              <ContentPresenter VerticalAlignment="Center"/>
            </StackPanel>
            <ControlTemplate.Triggers>
              <Trigger Property="IsChecked" Value="True">
                <Setter TargetName="box" Property="Background" Value="#191815"/>
                <Setter TargetName="box" Property="BorderBrush" Value="#191815"/>
                <Setter TargetName="checkMark" Property="Visibility" Value="Visible"/>
              </Trigger>
              <Trigger Property="IsMouseOver" Value="True">
                <Setter TargetName="box" Property="BorderBrush" Value="#C96442"/>
              </Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
  </Window.Resources>

  <Border Margin="16" CornerRadius="16" Background="#FAF9F5" BorderBrush="#DFDAD0" BorderThickness="1">
    <Border.Effect>
      <DropShadowEffect Color="#191815" BlurRadius="24" ShadowDepth="6" Opacity="0.16"/>
    </Border.Effect>

    <Grid>
      <Grid.ColumnDefinitions>
        <ColumnDefinition Width="236"/>
        <ColumnDefinition Width="*"/>
      </Grid.ColumnDefinitions>

      <!-- LEFT WARM SAND SIDEBAR -->
      <Border x:Name="LeftSidebarDrag" Grid.Column="0" Background="#F3F1EA" CornerRadius="15,0,0,15" BorderBrush="#E6E2D8" BorderThickness="0,0,1,0">
        <DockPanel LastChildFill="True">
          <!-- Brand Header -->
          <StackPanel DockPanel.Dock="Top" Margin="22,26,18,26" Orientation="Horizontal" VerticalAlignment="Center">
            <Border x:Name="BrandLogoHost" Width="40" Height="40" CornerRadius="10" Background="#141926">
              <Border x:Name="BrandLogoFill" CornerRadius="10" RenderOptions.BitmapScalingMode="HighQuality">
                <Border.Background>
                  <ImageBrush x:Name="BrandLogoBrush" Stretch="UniformToFill"/>
                </Border.Background>
              </Border>
            </Border>
            <StackPanel Margin="12,0,0,0" VerticalAlignment="Center">
              <TextBlock Text="奇点工厂" FontFamily="Microsoft YaHei UI, Georgia" FontSize="17" FontWeight="Bold" Foreground="#191815"/>
              <TextBlock x:Name="SidebarVersionText" Text="Windows 版 · v4.2.0" FontFamily="Microsoft YaHei UI, Consolas" FontSize="10.5" Foreground="#8A867C" Margin="0,3,0,0"/>
            </StackPanel>
          </StackPanel>

          <!-- Footer -->
          <Border DockPanel.Dock="Bottom" Margin="22,0,22,20" Padding="0,14,0,0" BorderBrush="#E6E2D8" BorderThickness="0,1,0,0">
            <StackPanel>
              <TextBlock x:Name="FooterVersionText" Text="Cosmic Factory v4.2.0" FontFamily="Consolas, Microsoft YaHei UI" FontSize="10.5" Foreground="#8A867C"/>
              <TextBlock Text="© 2026 CosmicAGI" FontFamily="Segoe UI" FontSize="10.5" Foreground="#9E9A90" Margin="0,3,0,0"/>
            </StackPanel>
          </Border>

          <!-- 3-Step Indicator List -->
          <StackPanel Margin="14,4,14,0">
            <Border x:Name="Step1Pill" CornerRadius="10" Padding="11,9" Background="#E7E3D7" Margin="0,0,0,6">
              <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                <Border x:Name="Step1Dot" Width="22" Height="22" CornerRadius="11" Background="#191815" BorderBrush="#191815" BorderThickness="1">
                  <TextBlock x:Name="Step1Num" Text="1" FontFamily="Consolas" FontSize="11" FontWeight="Bold" Foreground="#FAF9F5" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                </Border>
                <TextBlock x:Name="Step1Lbl" Text="安装位置" FontFamily="Microsoft YaHei UI" FontSize="13" FontWeight="SemiBold" Foreground="#191815" Margin="10,0,0,0" VerticalAlignment="Center"/>
              </StackPanel>
            </Border>

            <Border x:Name="Step2Pill" CornerRadius="10" Padding="11,9" Background="Transparent" Margin="0,0,0,6">
              <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                <Border x:Name="Step2Dot" Width="22" Height="22" CornerRadius="11" Background="#FFFFFF" BorderBrush="#D6D1C5" BorderThickness="1">
                  <TextBlock x:Name="Step2Num" Text="2" FontFamily="Consolas" FontSize="11" FontWeight="SemiBold" Foreground="#8A867C" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                </Border>
                <TextBlock x:Name="Step2Lbl" Text="部署组件" FontFamily="Microsoft YaHei UI" FontSize="13" FontWeight="Normal" Foreground="#6D6960" Margin="10,0,0,0" VerticalAlignment="Center"/>
              </StackPanel>
            </Border>

            <Border x:Name="Step3Pill" CornerRadius="10" Padding="11,9" Background="Transparent">
              <StackPanel Orientation="Horizontal" VerticalAlignment="Center">
                <Border x:Name="Step3Dot" Width="22" Height="22" CornerRadius="11" Background="#FFFFFF" BorderBrush="#D6D1C5" BorderThickness="1">
                  <TextBlock x:Name="Step3Num" Text="3" FontFamily="Consolas" FontSize="11" FontWeight="SemiBold" Foreground="#8A867C" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                </Border>
                <TextBlock x:Name="Step3Lbl" Text="完成安装" FontFamily="Microsoft YaHei UI" FontSize="13" FontWeight="Normal" Foreground="#6D6960" Margin="10,0,0,0" VerticalAlignment="Center"/>
              </StackPanel>
            </Border>
          </StackPanel>
        </DockPanel>
      </Border>

      <!-- RIGHT WARM ALABASTER CANVAS -->
      <Grid Grid.Column="1">
        <Grid.RowDefinitions>
          <RowDefinition Height="40"/>
          <RowDefinition Height="*"/>
          <RowDefinition Height="66"/>
        </Grid.RowDefinitions>

        <!-- Frameless Top Drag Bar & Subtle Controls -->
        <Grid x:Name="TopDragBar" Grid.Row="0" Background="Transparent">
          <StackPanel Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center" Margin="0,6,14,0">
            <Button x:Name="BtnMinimize" Content="—" Style="{StaticResource WinCtrlBtn}" Margin="0,0,4,0"/>
            <Button x:Name="BtnClose" Content="✕" Style="{StaticResource WinCtrlBtn}"/>
          </StackPanel>
        </Grid>

        <!-- BODY CONTENT AREA -->
        <Grid Grid.Row="1" Margin="36,4,36,16">

          <!-- VIEW 1: WELCOME & PATH -->
          <StackPanel x:Name="ViewWelcome" Visibility="Visible">
            <TextBlock Text="步骤 1 / 3" FontFamily="Microsoft YaHei UI, Consolas" FontSize="10.5" FontWeight="Bold" Foreground="#C96442"/>
            <TextBlock Text="安装 奇点工厂" FontFamily="Microsoft YaHei UI, Georgia" FontSize="26" FontWeight="SemiBold" Foreground="#191815" Margin="0,4,0,0"/>
            <TextBlock Text="Cosmic Factory 本地大模型推理工作台 · 自动识别本机显卡与内存" FontFamily="Microsoft YaHei UI" FontSize="12.5" Foreground="#666259" Margin="0,6,0,20"/>

            <!-- Hardware Auto-Check Card -->
            <Border Background="#FFFFFF" BorderBrush="#E6E2D8" BorderThickness="1" CornerRadius="12" Padding="16,14" Margin="0,0,0,18">
              <Grid>
                <Grid.ColumnDefinitions>
                  <ColumnDefinition Width="Auto"/>
                  <ColumnDefinition Width="*"/>
                  <ColumnDefinition Width="Auto"/>
                </Grid.ColumnDefinitions>
                <Border Grid.Column="0" Width="38" Height="38" CornerRadius="10" Background="#F3F1EA" BorderBrush="#E6E2D8" BorderThickness="1" Margin="0,0,14,0">
                  <Path Data="M 6,6 H 18 V 18 H 6 Z M 9,1 V 4 M 15,1 V 4 M 9,20 V 23 M 15,20 V 23 M 20,9 H 23 M 20,15 H 23 M 1,9 H 4 M 1,15 H 4"
                        Stroke="#5C5951" StrokeThickness="1.5" StrokeStartLineCap="Round" StrokeEndLineCap="Round"
                        Width="18" Height="18" Stretch="Uniform" HorizontalAlignment="Center" VerticalAlignment="Center"/>
                </Border>
                <StackPanel Grid.Column="1" VerticalAlignment="Center">
                  <TextBlock x:Name="HwGpuText" Text="NVIDIA GeForce RTX 5080" FontFamily="Segoe UI, Microsoft YaHei UI" FontSize="13.5" FontWeight="SemiBold" Foreground="#191815"/>
                  <TextBlock x:Name="HwDetailText" Text="16 GB 显存 · 64 GB 内存" FontFamily="Microsoft YaHei UI" FontSize="11.5" Foreground="#7A766D" Margin="0,3,0,0"/>
                </StackPanel>
                <Border Grid.Column="2" Background="#EBF3EE" BorderBrush="#C5DFCE" BorderThickness="1" CornerRadius="99" Padding="10,4" VerticalAlignment="Center">
                  <TextBlock x:Name="HwBadgeText" Text="✓ 硬件就绪" FontFamily="Microsoft YaHei UI" FontSize="11" FontWeight="SemiBold" Foreground="#3F7354"/>
                </Border>
              </Grid>
            </Border>

            <!-- Install Directory -->
            <TextBlock Text="安装位置" FontFamily="Microsoft YaHei UI" FontSize="12.5" FontWeight="Medium" Foreground="#3D3A34" Margin="0,0,0,8"/>
            <Grid>
              <Grid.ColumnDefinitions>
                <ColumnDefinition Width="*"/>
                <ColumnDefinition Width="10"/>
                <ColumnDefinition Width="Auto"/>
              </Grid.ColumnDefinitions>
              <Border Grid.Column="0" Background="#FFFFFF" BorderBrush="#DDD8CC" BorderThickness="1" CornerRadius="9" Padding="12,0" Height="38">
                <TextBox x:Name="PathTextBox" Background="Transparent" BorderThickness="0" VerticalContentAlignment="Center"
                         FontFamily="Consolas, Microsoft YaHei UI" FontSize="12" Foreground="#191815"/>
              </Border>
              <Button x:Name="BtnBrowse" Grid.Column="2" Content="更改目录" Style="{StaticResource GhostBtn}"/>
            </Grid>
            <TextBlock x:Name="DiskSpaceText" Text="无需管理员权限 · 预计占用约 320 MB" FontFamily="Microsoft YaHei UI" FontSize="11" Foreground="#8A867C" Margin="2,7,0,18"/>

            <!-- Shortcuts Checkboxes -->
            <StackPanel Orientation="Horizontal">
              <CheckBox x:Name="ChkDesktop" Content="创建桌面快捷方式" IsChecked="True" Style="{StaticResource WarmCheckBox}" Margin="0,0,26,0"/>
              <CheckBox x:Name="ChkStartMenu" Content="添加到开始菜单" IsChecked="True" Style="{StaticResource WarmCheckBox}"/>
            </StackPanel>
          </StackPanel>

          <!-- VIEW 2: DEPLOYING PROGRESS -->
          <StackPanel x:Name="ViewProgress" Visibility="Collapsed">
            <TextBlock Text="步骤 2 / 3" FontFamily="Microsoft YaHei UI, Consolas" FontSize="10.5" FontWeight="Bold" Foreground="#C96442"/>
            <Grid Margin="0,4,0,0">
              <TextBlock Text="正在安装" FontFamily="Microsoft YaHei UI" FontSize="26" FontWeight="SemiBold" Foreground="#191815" VerticalAlignment="Center"/>
              <TextBlock x:Name="PctText" Text="0%" FontFamily="Consolas" FontSize="25" FontWeight="Bold" Foreground="#C96442" HorizontalAlignment="Right" VerticalAlignment="Center"/>
            </Grid>
            <TextBlock x:Name="ProgressSubText" Text="正在配置推理引擎与本地运行环境" FontFamily="Microsoft YaHei UI" FontSize="12.5" Foreground="#666259" Margin="0,4,0,14"/>

            <!-- Terracotta Flat Progress Bar -->
            <Border x:Name="ProgTrack" Height="7" CornerRadius="4" Background="#EAE6DC" ClipToBounds="True" Margin="0,0,0,16">
              <Border x:Name="ProgFill" Width="0" HorizontalAlignment="Left" CornerRadius="4" Background="#C96442"/>
            </Border>

            <!-- 4-Stage Milestone Checklist -->
            <Border Background="#FFFFFF" BorderBrush="#E6E2D8" BorderThickness="1" CornerRadius="12" Padding="16,6" Margin="0,0,0,14">
              <StackPanel>
                <Grid Height="33">
                  <TextBlock Text="主程序与界面资源" FontFamily="Microsoft YaHei UI" FontSize="12.5" Foreground="#2B2924" VerticalAlignment="Center"/>
                  <TextBlock x:Name="Stage1Status" Text="等待中" FontFamily="Consolas, Microsoft YaHei UI" FontSize="11.5" Foreground="#8A867C" HorizontalAlignment="Right" VerticalAlignment="Center"/>
                </Grid>
                <Border Height="1" Background="#F0EDE5"/>
                <Grid Height="33">
                  <TextBlock Text="Python 运行时与后端服务" FontFamily="Microsoft YaHei UI" FontSize="12.5" Foreground="#2B2924" VerticalAlignment="Center"/>
                  <TextBlock x:Name="Stage2Status" Text="等待中" FontFamily="Consolas, Microsoft YaHei UI" FontSize="11.5" Foreground="#8A867C" HorizontalAlignment="Right" VerticalAlignment="Center"/>
                </Grid>
                <Border Height="1" Background="#F0EDE5"/>
                <Grid Height="33">
                  <TextBlock Text="硬件加速脚本与多引擎配置" FontFamily="Microsoft YaHei UI" FontSize="12.5" Foreground="#2B2924" VerticalAlignment="Center"/>
                  <TextBlock x:Name="Stage3Status" Text="等待中" FontFamily="Consolas, Microsoft YaHei UI" FontSize="11.5" Foreground="#8A867C" HorizontalAlignment="Right" VerticalAlignment="Center"/>
                </Grid>
                <Border Height="1" Background="#F0EDE5"/>
                <Grid Height="33">
                  <TextBlock Text="快捷方式与系统应用注册" FontFamily="Microsoft YaHei UI" FontSize="12.5" Foreground="#2B2924" VerticalAlignment="Center"/>
                  <TextBlock x:Name="Stage4Status" Text="等待中" FontFamily="Consolas, Microsoft YaHei UI" FontSize="11.5" Foreground="#8A867C" HorizontalAlignment="Right" VerticalAlignment="Center"/>
                </Grid>
              </StackPanel>
            </Border>

            <!-- Warm Parchment Live Log Box -->
            <Border Background="#F3F1EA" BorderBrush="#E6E2D8" BorderThickness="1" CornerRadius="10" Padding="12,9" Height="98">
              <TextBox x:Name="LogTextBox" IsReadOnly="True" Background="Transparent" BorderThickness="0"
                       FontFamily="Consolas, Microsoft YaHei UI" FontSize="10.5" Foreground="#5C5951"
                       TextWrapping="NoWrap" VerticalScrollBarVisibility="Auto" AcceptsReturn="True"/>
            </Border>

            <!-- Error Banner (Hidden unless install fails) -->
            <Border x:Name="ErrBanner" Visibility="Collapsed" Margin="0,10,0,0" Padding="12,8" CornerRadius="9" Background="#FBECEB" BorderBrush="#E8B8B4" BorderThickness="1">
              <TextBlock x:Name="ErrText" FontFamily="Microsoft YaHei UI" FontSize="11.5" Foreground="#B53F37" TextWrapping="Wrap"/>
            </Border>
          </StackPanel>

          <!-- VIEW 3: COMPLETE -->
          <StackPanel x:Name="ViewComplete" Visibility="Collapsed" VerticalAlignment="Center" Margin="0,-10,0,0">
            <Border Width="48" Height="48" CornerRadius="13" Background="#EBF3EE" BorderBrush="#C5DFCE" BorderThickness="1" HorizontalAlignment="Left">
              <Path Data="M 5,12.5 L 10,17.5 L 19.5,7.5" Stroke="#3F7354" StrokeThickness="2.4" StrokeStartLineCap="Round" StrokeEndLineCap="Round" StrokeLineJoin="Round"
                    Width="22" Height="22" Stretch="Uniform" HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <TextBlock Text="步骤 3 / 3" FontFamily="Microsoft YaHei UI, Consolas" FontSize="10.5" FontWeight="Bold" Foreground="#3F7354" Margin="0,16,0,0"/>
            <TextBlock Text="奇点工厂 已安装完成" FontFamily="Microsoft YaHei UI, Georgia" FontSize="26" FontWeight="SemiBold" Foreground="#191815" Margin="0,4,0,0"/>
            <TextBlock Text="Cosmic Factory 运行环境与快捷方式已配置就绪，现在即可启动本地推理工作台。" FontFamily="Microsoft YaHei UI" FontSize="13" Foreground="#666259" Margin="0,8,0,24"/>

            <Border Background="#FFFFFF" BorderBrush="#E6E2D8" BorderThickness="1" CornerRadius="12" Padding="18,16">
              <Grid>
                <Grid.ColumnDefinitions>
                  <ColumnDefinition Width="*"/>
                  <ColumnDefinition Width="1"/>
                  <ColumnDefinition Width="*"/>
                  <ColumnDefinition Width="1"/>
                  <ColumnDefinition Width="*"/>
                </Grid.ColumnDefinitions>
                <StackPanel Grid.Column="0" Margin="0,0,12,0">
                  <TextBlock Text="硬件加速" FontFamily="Microsoft YaHei UI" FontSize="11" Foreground="#8A867C"/>
                  <TextBlock x:Name="DoneAccelText" Text="RTX 5080 · CUDA" FontFamily="Segoe UI, Microsoft YaHei UI" FontSize="13" FontWeight="SemiBold" Foreground="#191815" Margin="0,5,0,0" TextTrimming="CharacterEllipsis"/>
                </StackPanel>
                <Border Grid.Column="1" Background="#ECE8DE" Margin="0,2"/>
                <StackPanel Grid.Column="2" Margin="14,0,12,0">
                  <TextBlock Text="本地网关" FontFamily="Microsoft YaHei UI" FontSize="11" Foreground="#8A867C"/>
                  <TextBlock Text="127.0.0.1:1234" FontFamily="Consolas" FontSize="13" FontWeight="SemiBold" Foreground="#191815" Margin="0,5,0,0"/>
                </StackPanel>
                <Border Grid.Column="3" Background="#ECE8DE" Margin="0,2"/>
                <StackPanel Grid.Column="4" Margin="14,0,0,0">
                  <TextBlock Text="当前版本" FontFamily="Microsoft YaHei UI" FontSize="11" Foreground="#8A867C"/>
                  <TextBlock x:Name="DoneVersionText" Text="v4.2.0 就绪" FontFamily="Consolas, Microsoft YaHei UI" FontSize="13" FontWeight="SemiBold" Foreground="#3F7354" Margin="0,5,0,0"/>
                </StackPanel>
              </Grid>
            </Border>
          </StackPanel>
        </Grid>

        <!-- BOTTOM FOOTER ACTION BAR -->
        <Border Grid.Row="2" Background="#F6F4EE" BorderBrush="#E6E2D8" BorderThickness="0,1,0,0" CornerRadius="0,0,15,0" Padding="36,0">
          <Grid>
            <TextBlock x:Name="FooterHintText" Text="无需管理员权限 · 随时可完整卸载" FontFamily="Microsoft YaHei UI" FontSize="11.5" Foreground="#8A867C" VerticalAlignment="Center"/>
            <StackPanel Orientation="Horizontal" HorizontalAlignment="Right" VerticalAlignment="Center">
              <Button x:Name="BtnSecondary" Content="取消" Style="{StaticResource GhostBtn}" Margin="0,0,10,0"/>
              <Button x:Name="BtnPrimary" Content="立即安装" Style="{StaticResource PrimaryBtn}"/>
            </StackPanel>
          </Grid>
        </Border>
      </Grid>
    </Grid>
  </Border>
</Window>
"@

$reader = New-Object System.Xml.XmlNodeReader $xaml
$window = [Windows.Markup.XamlReader]::Load($reader)

# Bind controls
$BrandLogoFill      = $window.FindName("BrandLogoFill")
$SidebarVersionText = $window.FindName("SidebarVersionText")
$FooterVersionText  = $window.FindName("FooterVersionText")
$LeftSidebarDrag    = $window.FindName("LeftSidebarDrag")
$TopDragBar         = $window.FindName("TopDragBar")
$BtnMinimize        = $window.FindName("BtnMinimize")
$BtnClose           = $window.FindName("BtnClose")

$Step1Pill = $window.FindName("Step1Pill"); $Step1Dot = $window.FindName("Step1Dot"); $Step1Num = $window.FindName("Step1Num"); $Step1Lbl = $window.FindName("Step1Lbl")
$Step2Pill = $window.FindName("Step2Pill"); $Step2Dot = $window.FindName("Step2Dot"); $Step2Num = $window.FindName("Step2Num"); $Step2Lbl = $window.FindName("Step2Lbl")
$Step3Pill = $window.FindName("Step3Pill"); $Step3Dot = $window.FindName("Step3Dot"); $Step3Num = $window.FindName("Step3Num"); $Step3Lbl = $window.FindName("Step3Lbl")

$ViewWelcome     = $window.FindName("ViewWelcome")
$ViewProgress    = $window.FindName("ViewProgress")
$ViewComplete    = $window.FindName("ViewComplete")
$HwGpuText       = $window.FindName("HwGpuText")
$HwDetailText    = $window.FindName("HwDetailText")
$HwBadgeText     = $window.FindName("HwBadgeText")
$PathTextBox     = $window.FindName("PathTextBox")
$BtnBrowse       = $window.FindName("BtnBrowse")
$DiskSpaceText   = $window.FindName("DiskSpaceText")
$ChkDesktop      = $window.FindName("ChkDesktop")
$ChkStartMenu    = $window.FindName("ChkStartMenu")

$PctText         = $window.FindName("PctText")
$ProgressSubText = $window.FindName("ProgressSubText")
$ProgTrack       = $window.FindName("ProgTrack")
$ProgFill        = $window.FindName("ProgFill")
$Stage1Status    = $window.FindName("Stage1Status")
$Stage2Status    = $window.FindName("Stage2Status")
$Stage3Status    = $window.FindName("Stage3Status")
$Stage4Status    = $window.FindName("Stage4Status")
$LogTextBox      = $window.FindName("LogTextBox")
$ErrBanner       = $window.FindName("ErrBanner")
$ErrText         = $window.FindName("ErrText")

$DoneAccelText   = $window.FindName("DoneAccelText")
$DoneVersionText = $window.FindName("DoneVersionText")
$FooterHintText  = $window.FindName("FooterHintText")
$BtnSecondary    = $window.FindName("BtnSecondary")
$BtnPrimary      = $window.FindName("BtnPrimary")

# Load official logo into rounded Border ImageBrush + taskbar icon
if ($Logo -and (Test-Path $Logo)) {
  $bmp = New-Object System.Windows.Media.Imaging.BitmapImage
  $bmp.BeginInit()
  $bmp.CacheOption = [System.Windows.Media.Imaging.BitmapCacheOption]::OnLoad
  $bmp.UriSource = New-Object System.Uri($Logo)
  $bmp.EndInit()
  $bmp.Freeze()
  $imgBrush = New-Object System.Windows.Media.ImageBrush($bmp)
  $imgBrush.Stretch = [System.Windows.Media.Stretch]::UniformToFill
  [System.Windows.Media.RenderOptions]::SetBitmapScalingMode($imgBrush, [System.Windows.Media.BitmapScalingMode]::HighQuality)
  $BrandLogoFill.Background = $imgBrush
  $window.Icon = $bmp
}

$SidebarVersionText.Text = "Windows 版 · v$Version"
$FooterVersionText.Text = "Cosmic Factory v$Version"
$DoneVersionText.Text = "v$Version 就绪"
$HwGpuText.Text = $hw.GpuName
$HwDetailText.Text = $hw.Detail
$HwBadgeText.Text = $hw.Badge
$DoneAccelText.Text = $hw.AccelShort
$PathTextBox.Text = $InstallDir
$DiskSpaceText.Text = Get-DiskSpaceLabel $InstallDir

$script:Stage = 1
$script:IsInstalling = $false
$script:InstalledExePath = ""

$brushConv = New-Object System.Windows.Media.BrushConverter
function Brush([string]$hex) { return $brushConv.ConvertFromString($hex) }

function Set-StepVisual([int]$Current) {
  $pills = @($Step1Pill, $Step2Pill, $Step3Pill)
  $dots  = @($Step1Dot,  $Step2Dot,  $Step3Dot)
  $nums  = @($Step1Num,  $Step2Num,  $Step3Num)
  $lbls  = @($Step1Lbl,  $Step2Lbl,  $Step3Lbl)
  for ($i = 0; $i -lt 3; $i++) {
    $idx = $i + 1
    if ($idx -lt $Current) {
      $pills[$i].Background = [System.Windows.Media.Brushes]::Transparent
      $dots[$i].Background  = Brush "#EBF3EE"
      $dots[$i].BorderBrush = Brush "#C5DFCE"
      $nums[$i].Text        = "✓"
      $nums[$i].Foreground  = Brush "#3F7354"
      $lbls[$i].Foreground  = Brush "#3D3A34"
      $lbls[$i].FontWeight  = "Normal"
    } elseif ($idx -eq $Current) {
      $pills[$i].Background = Brush "#E7E3D7"
      $dots[$i].Background  = Brush "#191815"
      $dots[$i].BorderBrush = Brush "#191815"
      $nums[$i].Text        = "$idx"
      $nums[$i].Foreground  = Brush "#FAF9F5"
      $lbls[$i].Foreground  = Brush "#191815"
      $lbls[$i].FontWeight  = "SemiBold"
    } else {
      $pills[$i].Background = [System.Windows.Media.Brushes]::Transparent
      $dots[$i].Background  = Brush "#FFFFFF"
      $dots[$i].BorderBrush = Brush "#D6D1C5"
      $nums[$i].Text        = "$idx"
      $nums[$i].Foreground  = Brush "#8A867C"
      $lbls[$i].Foreground  = Brush "#6D6960"
      $lbls[$i].FontWeight  = "Normal"
    }
  }
}

function Update-ProgressUI([int]$Pct, [string]$LogLine, [int]$Phase) {
  $window.Dispatcher.Invoke([Action]{
    $clamped = [math]::Max(0, [math]::Min(100, $Pct))
    $PctText.Text = "$clamped%"
    $trackW = $ProgTrack.ActualWidth
    if ($trackW -le 0) { $trackW = 540 }
    $ProgFill.Width = [math]::Round($trackW * ($clamped / 100.0))

    if ($LogLine) {
      $ts = (Get-Date).ToString("HH:mm:ss")
      if ($LogTextBox.Text.Length -gt 0) { $LogTextBox.AppendText("`r`n") }
      $LogTextBox.AppendText("[$ts] $LogLine")
      $LogTextBox.ScrollToEnd()
    }

    $stages = @($Stage1Status, $Stage2Status, $Stage3Status, $Stage4Status)
    for ($s = 0; $s -lt 4; $s++) {
      $num = $s + 1
      if ($num -lt $Phase) {
        $stages[$s].Text = "完成"
        $stages[$s].Foreground = Brush "#3F7354"
        $stages[$s].FontWeight = "SemiBold"
      } elseif ($num -eq $Phase) {
        $stages[$s].Text = if ($clamped -lt 100) { "$clamped%" } else { "完成" }
        $stages[$s].Foreground = if ($clamped -lt 100) { Brush "#C96442" } else { Brush "#3F7354" }
        $stages[$s].FontWeight = "SemiBold"
      } else {
        $stages[$s].Text = "等待中"
        $stages[$s].Foreground = Brush "#8A867C"
        $stages[$s].FontWeight = "Normal"
      }
    }
  })
}

# Drag support
$dragHandler = {
  param($s, $e)
  if ($e.LeftButton -eq [System.Windows.Input.MouseButtonState]::Pressed) {
    try { $window.DragMove() } catch {}
  }
}
$LeftSidebarDrag.Add_MouseLeftButtonDown($dragHandler)
$TopDragBar.Add_MouseLeftButtonDown($dragHandler)

$BtnMinimize.Add_Click({ $window.WindowState = [System.Windows.WindowState]::Minimized })
$BtnClose.Add_Click({
  if (-not $script:IsInstalling) { $window.Close() }
})

$PathTextBox.Add_TextChanged({
  $DiskSpaceText.Text = Get-DiskSpaceLabel $PathTextBox.Text
})

$BtnBrowse.Add_Click({
  $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
  $dlg.Description = "选择 奇点工厂 · Cosmic Factory 安装目录"
  $dlg.SelectedPath = $PathTextBox.Text
  $dlg.ShowNewFolderButton = $true
  if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    $chosen = $dlg.SelectedPath
    if (-not ($chosen -match "(Cosmic\s*Factory|奇点工厂)$")) {
      $chosen = Join-Path $chosen "Cosmic Factory"
    }
    $PathTextBox.Text = $chosen
  }
})

$BtnSecondary.Add_Click({
  if ($script:Stage -eq 1) {
    $window.Close()
  } elseif ($script:Stage -eq 3) {
    $window.Close()
  }
})

$BtnPrimary.Add_Click({
  if ($script:Stage -eq 3) {
    if ($script:InstalledExePath -and (Test-Path $script:InstalledExePath)) {
      $wd = Split-Path -Parent $script:InstalledExePath
      Start-Process -FilePath $script:InstalledExePath -WorkingDirectory $wd
    }
    $window.Close()
    return
  }

  if ($script:Stage -ne 1 -or $script:IsInstalling) { return }

  $target = $PathTextBox.Text.Trim()
  if (-not $target) { return }
  $makeDesk = [bool]$ChkDesktop.IsChecked
  $makeMenu = [bool]$ChkStartMenu.IsChecked

  $script:Stage = 2
  $script:IsInstalling = $true
  Set-StepVisual 2
  $ViewWelcome.Visibility  = "Collapsed"
  $ViewProgress.Visibility = "Visible"
  $LogTextBox.Text         = ""
  $ErrBanner.Visibility    = "Collapsed"
  $BtnSecondary.Visibility = "Collapsed"
  $BtnPrimary.Content      = "安装中..."
  $BtnPrimary.IsEnabled    = $false
  $BtnClose.IsEnabled      = $false
  $FooterHintText.Text     = "正在部署文件到目标目录..."

  Update-ProgressUI 3 "准备安装目录: $target" 1

  # Run real installation off the UI thread via PowerShell Runspace
  $rs = [System.Management.Automation.Runspaces.RunspaceFactory]::CreateRunspace()
  $rs.ApartmentState = "STA"
  $rs.ThreadOptions  = "ReuseThread"
  $rs.Open()
  $ps = [System.Management.Automation.PowerShell]::Create()
  $ps.Runspace = $rs

  $sync = [hashtable]::Synchronized(@{
    Window       = $window
    PctText      = $PctText
    ProgTrack    = $ProgTrack
    ProgFill     = $ProgFill
    LogTextBox   = $LogTextBox
    Stage1       = $Stage1Status
    Stage2       = $Stage2Status
    Stage3       = $Stage3Status
    Stage4       = $Stage4Status
    FooterHint   = $FooterHintText
    ViewProgress = $ViewProgress
    ViewComplete = $ViewComplete
    BtnPrimary   = $BtnPrimary
    BtnSecondary = $BtnSecondary
    BtnClose     = $BtnClose
    ErrBanner    = $ErrBanner
    ErrText      = $ErrText
    TargetDir    = $target
    Payload      = $Payload
    SevenZip     = $SevenZip
    Uninstaller  = $Uninstaller
    Version      = $Version
    MakeDesk     = $makeDesk
    MakeMenu     = $makeMenu
    DoneExe      = ""
    FailedErr    = ""
    Completed    = $false
  })

  [void]$ps.AddScript({
    param($S)
    $bc = New-Object System.Windows.Media.BrushConverter
    $emit = {
      param([int]$pct, [string]$msg, [int]$phase, [string]$hint)
      $S.Window.Dispatcher.Invoke([Action]{
        $c = [math]::Max(0, [math]::Min(100, $pct))
        $S.PctText.Text = "$c%"
        $w = $S.ProgTrack.ActualWidth
        if ($w -le 0) { $w = 540 }
        $S.ProgFill.Width = [math]::Round($w * ($c / 100.0))
        if ($hint) { $S.FooterHint.Text = $hint }
        if ($msg) {
          $ts = (Get-Date).ToString("HH:mm:ss")
          if ($S.LogTextBox.Text.Length -gt 0) { $S.LogTextBox.AppendText("`r`n") }
          $S.LogTextBox.AppendText("[$ts] $msg")
          $S.LogTextBox.ScrollToEnd()
        }
        $arr = @($S.Stage1, $S.Stage2, $S.Stage3, $S.Stage4)
        for ($i = 0; $i -lt 4; $i++) {
          $k = $i + 1
          if ($k -lt $phase) {
            $arr[$i].Text = "完成"; $arr[$i].Foreground = $bc.ConvertFromString("#3F7354"); $arr[$i].FontWeight = "SemiBold"
          } elseif ($k -eq $phase) {
            $arr[$i].Text = if ($c -lt 100) { "$c%" } else { "完成" }
            $arr[$i].Foreground = if ($c -lt 100) { $bc.ConvertFromString("#C96442") } else { $bc.ConvertFromString("#3F7354") }
            $arr[$i].FontWeight = "SemiBold"
          } else {
            $arr[$i].Text = "等待中"; $arr[$i].Foreground = $bc.ConvertFromString("#8A867C"); $arr[$i].FontWeight = "Normal"
          }
        }
      })
    }

    try {
      & $emit 6 "检查并关闭已运行的旧版进程..." 1 "正在清理运行中进程..."
      foreach ($n in @("Cosmic Factory", "CosmicVLLM")) {
        Get-Process -Name $n -ErrorAction SilentlyContinue | ForEach-Object {
          try { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue } catch {}
        }
      }
      try {
        Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | ForEach-Object {
          if ($_.ProcessId -eq $PID) { return }
          $inTarget = ($S.TargetDir -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($S.TargetDir, [System.StringComparison]::OrdinalIgnoreCase))
          $inLegacyDir = ($_.ExecutablePath -and $_.ExecutablePath -like "*\Programs\Cosmic*\*.exe" -and $_.Name -notlike "*Bots*")
          $isWorker = ($_.CommandLine -and $_.CommandLine -match 'cosmicvllm' -and $_.Name -match 'python|node|electron')
          if ($inTarget -or $inLegacyDir -or $isWorker) {
            try { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } catch {}
          }
        }
      } catch {}
      Start-Sleep -Milliseconds 500

      New-Item -ItemType Directory -Path $S.TargetDir -Force | Out-Null
      & $emit 12 "正在解压 奇点工厂 主程序与内置 Python 运行时..." 1 "正在高速解压组件..."

      $psi = New-Object System.Diagnostics.ProcessStartInfo
      $psi.FileName = $S.SevenZip
      $psi.Arguments = "x -y -bsp1 -o`"$($S.TargetDir)`" `"$($S.Payload)`""
      $psi.UseShellExecute = $false
      $psi.RedirectStandardOutput = $true
      $psi.RedirectStandardError = $true
      $psi.CreateNoWindow = $true
      $proc = [System.Diagnostics.Process]::Start($psi)

      $lastPct = 12
      $reader = $proc.StandardOutput
      $buf = ""
      $loggedStage2 = $false
      $loggedStage3 = $false

      while (-not $proc.HasExited -or -not $reader.EndOfStream) {
        $ch = $reader.Read()
        if ($ch -eq -1) {
          Start-Sleep -Milliseconds 25
          continue
        }
        $c = [char]$ch
        if ($c -eq "`r" -or $c -eq "`n" -or $c -eq "`b") {
          if ($buf -match '(\d{1,3})%') {
            $rawP = [int]$Matches[1]
            $mapped = 12 + [math]::Round($rawP * 0.76)
            if ($mapped -gt $lastPct) {
              $lastPct = $mapped
              $phase = 1
              $logLine = ""
              if ($mapped -ge 40 -and -not $loggedStage2) {
                $loggedStage2 = $true
                $logLine = "正在部署内置 Python 3.12 运行时与本地网关服务..."
              } elseif ($mapped -ge 72 -and -not $loggedStage3) {
                $loggedStage3 = $true
                $logLine = "正在配置硬件加速档案与多引擎推理环境..."
              }
              if ($mapped -ge 72) { $phase = 3 }
              elseif ($mapped -ge 38) { $phase = 2 }
              & $emit $mapped $logLine $phase "正在部署核心文件 ($mapped%)..."
            }
          }
          $buf = ""
        } else {
          $buf += $c
          if ($buf.Length -gt 200) { $buf = $buf.Substring($buf.Length - 80) }
        }
      }
      $proc.WaitForExit()
      if ($proc.ExitCode -ne 0) {
        $errOut = $proc.StandardError.ReadToEnd()
        throw "组件解压失败（退出码 $($proc.ExitCode)）：$errOut"
      }

      & $emit 90 "核心文件校验通过，正在配置快捷方式..." 4 "正在创建桌面与开始菜单快捷方式..."

      $exePath = Join-Path $S.TargetDir "Cosmic Factory.exe"
      if (-not (Test-Path $exePath)) {
        $alt = Get-ChildItem -Path $S.TargetDir -Filter "*.exe" -File | Where-Object { $_.Name -notmatch "Uninstall|elevate|7za" } | Select-Object -First 1
        if ($alt) { $exePath = $alt.FullName }
      }
      $uninstDst = Join-Path $S.TargetDir "Uninstall Cosmic Factory.exe"
      if ($S.Uninstaller -and (Test-Path $S.Uninstaller)) {
        Copy-Item -Path $S.Uninstaller -Destination $uninstDst -Force
      }

      $desktopDir = [Environment]::GetFolderPath("Desktop")
      $startPrograms = [Environment]::GetFolderPath("Programs")
      foreach ($stale in @(
        (Join-Path $desktopDir "CosmicVLLM.lnk"),
        (Join-Path $desktopDir "Cosmic Factory.lnk"),
        (Join-Path $startPrograms "CosmicVLLM.lnk"),
        (Join-Path $startPrograms "Cosmic Factory.lnk")
      )) {
        if (Test-Path $stale) { Remove-Item -Path $stale -Force -ErrorAction SilentlyContinue }
      }

      $wsh = New-Object -ComObject WScript.Shell
      if ($S.MakeDesk) {
        $sc = $wsh.CreateShortcut((Join-Path $desktopDir "奇点工厂.lnk"))
        $sc.TargetPath = $exePath; $sc.WorkingDirectory = $S.TargetDir; $sc.IconLocation = "$exePath,0"
        $sc.Description = "奇点工厂 · Cosmic Factory 本地大模型工作台"; $sc.Save()
      }
      if ($S.MakeMenu) {
        $sc = $wsh.CreateShortcut((Join-Path $startPrograms "奇点工厂.lnk"))
        $sc.TargetPath = $exePath; $sc.WorkingDirectory = $S.TargetDir; $sc.IconLocation = "$exePath,0"
        $sc.Description = "奇点工厂 · Cosmic Factory 本地大模型工作台"; $sc.Save()
      }

      & $emit 96 "正在注册系统卸载入口与程序信息..." 4 "正在完成最后配置..."
      $regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\ai.cosmic.vllm"
      New-Item -Path $regPath -Force | Out-Null
      Set-ItemProperty -Path $regPath -Name "DisplayName" -Value "奇点工厂 · Cosmic Factory"
      Set-ItemProperty -Path $regPath -Name "DisplayVersion" -Value $S.Version
      Set-ItemProperty -Path $regPath -Name "Publisher" -Value "CosmicAGI"
      Set-ItemProperty -Path $regPath -Name "InstallLocation" -Value $S.TargetDir
      Set-ItemProperty -Path $regPath -Name "DisplayIcon" -Value "$exePath,0"
      if (Test-Path $uninstDst) {
        Set-ItemProperty -Path $regPath -Name "UninstallString" -Value "`"$uninstDst`""
        Set-ItemProperty -Path $regPath -Name "QuietUninstallString" -Value "`"$uninstDst`" /S"
      }
      Set-ItemProperty -Path $regPath -Name "NoModify" -Value 1 -Type DWord
      Set-ItemProperty -Path $regPath -Name "NoRepair" -Value 1 -Type DWord
      Set-ItemProperty -Path $regPath -Name "EstimatedSize" -Value 320000 -Type DWord

      # Remove old legacy CosmicVLLM uninstall key if present so Apps & Features has one clean entry
      $oldReg = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\5d1e5b41-7084-51a2-99ea-6520e3745155"
      if (Test-Path $oldReg) { Remove-Item -Path $oldReg -Recurse -Force -ErrorAction SilentlyContinue }

      & $emit 100 "奇点工厂 · Cosmic Factory v$($S.Version) 部署完成！" 5 "安装已完成"
      $S.DoneExe = $exePath
      $S.Completed = $true
      Start-Sleep -Milliseconds 420
    } catch {
      $S.FailedErr = $_.Exception.Message
    }
  }).AddArgument($sync)

  $script:InstallRs = $rs
  $script:InstallPs = $ps
  $script:InstallSync = $sync
  $script:InstallHandle = $ps.BeginInvoke()

  # Poll completion gently on UI DispatcherTimer (80ms) using $script: refs so PS 5.1 event scope always sees live handles
  $script:InstallTimer = New-Object System.Windows.Threading.DispatcherTimer
  $script:InstallTimer.Interval = [TimeSpan]::FromMilliseconds(80)
  $script:InstallTimer.Add_Tick({
    if ($script:InstallHandle -and $script:InstallHandle.IsCompleted) {
      $script:InstallTimer.Stop()
      try { $script:InstallPs.EndInvoke($script:InstallHandle) } catch {}
      try { $script:InstallPs.Dispose() } catch {}
      try { $script:InstallRs.Close(); $script:InstallRs.Dispose() } catch {}
      $script:InstallHandle = $null
      $script:IsInstalling = $false
      $BtnClose.IsEnabled = $true

      if ($script:InstallSync.Completed) {
        $script:InstalledExePath = $script:InstallSync.DoneExe
        $script:Stage = 3
        Set-StepVisual 3
        $ViewProgress.Visibility = "Collapsed"
        $ViewComplete.Visibility = "Visible"
        $BtnSecondary.Content    = "稍后启动"
        $BtnSecondary.Visibility = "Visible"
        $BtnPrimary.Content      = "立即启动 奇点工厂"
        $BtnPrimary.IsEnabled    = $true
        $FooterHintText.Text     = "已注册至 Windows 应用列表 · 随时可卸载"
      } else {
        $script:Stage = 1
        $ErrText.Text = if ($script:InstallSync.FailedErr) { $script:InstallSync.FailedErr } else { "安装过程出现异常，请检查磁盘空间或关闭杀毒软件拦截后重试。" }
        $ErrBanner.Visibility    = "Visible"
        $BtnSecondary.Content    = "关闭"
        $BtnSecondary.Visibility = "Visible"
        $BtnPrimary.Content      = "重试安装"
        $BtnPrimary.IsEnabled    = $true
        $FooterHintText.Text     = "安装中断"
      }
    }
  })
  $script:InstallTimer.Start()
})

$window.Add_Loaded({
  $window.Topmost = $true
  $window.Activate() | Out-Null
  $window.Topmost = $false
})

Set-StepVisual 1
[void]$window.ShowDialog()
exit 0
