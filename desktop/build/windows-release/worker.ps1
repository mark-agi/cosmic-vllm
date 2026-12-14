$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$oid = '1.3.6.1.5.5.7.3.3'
$now = Get-Date
$pin = $env:COSMIC_WIN_CERT_SHA256
$selector = $env:WIN_CERT_THUMBPRINT
$state = [ordered]@{ visible = 0; matched = 0; valid = 0; connected = 0; trusted = 0; selector = '' }
foreach ($cert in @(Get-ChildItem -Path 'Cert:\CurrentUser\My', 'Cert:\LocalMachine\My' -CodeSigningCert)) {
    $state.visible++
    $hash = [System.Security.Cryptography.SHA256]::Create()
    try { $digest = [BitConverter]::ToString($hash.ComputeHash($cert.RawData)).Replace('-', '') }
    finally { $hash.Dispose() }
    if ($pin -ne $digest -or ($selector -and $selector -ne $cert.Thumbprint)) { continue }
    $state.matched++
    if ($cert.NotBefore -gt $now -or $cert.NotAfter -le $now) { continue }
    $state.valid++
    if (-not $cert.HasPrivateKey) { continue }
    $state.connected++
    $chain = New-Object System.Security.Cryptography.X509Certificates.X509Chain
    try {
        $chain.ChainPolicy.RevocationMode = [System.Security.Cryptography.X509Certificates.X509RevocationMode]::Online
        $chain.ChainPolicy.RevocationFlag = [System.Security.Cryptography.X509Certificates.X509RevocationFlag]::ExcludeRoot
        $chain.ChainPolicy.UrlRetrievalTimeout = [TimeSpan]::FromSeconds(10)
        $chain.ChainPolicy.ApplicationPolicy.Add((New-Object System.Security.Cryptography.Oid($oid))) | Out-Null
        if ($chain.Build($cert)) {
            $state.trusted++
            $state.selector = $cert.Thumbprint
        }
    } finally { $chain.Dispose() }
}
$state | ConvertTo-Json -Compress
