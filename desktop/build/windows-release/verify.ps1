$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
$file=Get-Item -LiteralPath $env:COSMIC_VERIFY_FILE -ErrorAction Stop
if ($file.PSIsContainer -or ($file.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -or $file.Extension -ne '.exe') { throw 'Expected a regular Windows executable' }
$before=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
$signature=Get-AuthenticodeSignature -LiteralPath $file.FullName
$v=[System.Diagnostics.FileVersionInfo]::GetVersionInfo($file.FullName)
$certificateHash=$null
if ($signature.SignerCertificate) {
  $hash=[Security.Cryptography.SHA256]::Create()
  try { $certificateHash=[BitConverter]::ToString($hash.ComputeHash($signature.SignerCertificate.RawData)).Replace('-','') }
  finally { $hash.Dispose() }
}
$after=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
if ($before -ne $after) { throw 'File changed during signature validation' }
[pscustomobject]@{status=$signature.Status.ToString();type=$signature.SignatureType.ToString();certSha256=$certificateHash;timestamped=($null -ne $signature.TimeStamperCertificate);product=$v.ProductName;version=$v.ProductVersion;fileVersion=$v.FileVersion;sha256=$after;size=$file.Length} | ConvertTo-Json -Compress
