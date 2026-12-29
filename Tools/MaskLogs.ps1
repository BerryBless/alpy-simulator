param(
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$targets = @()
foreach ($sub in @('Logs', 'Captures')) {
    $dir = Join-Path $root $sub
    if (Test-Path $dir) {
        $targets += Get-ChildItem -Path $dir -Recurse -File -Include *.log,*.txt,*.json,*.md,*.xml
    }
}

$ipPattern = '(?<!\d)(10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?!\d)'
$secretPattern = '(?i)(Bearer\s+[0-9a-f]{16,}|Bearer\s+token:\s*[0-9a-f]{16,}|auth_token["'':=\s]+[0-9a-f]{16,})'
$hits = 0

foreach ($f in $targets) {
    $text = Get-Content -Raw -Encoding UTF8 $f.FullName
    $mIp = [regex]::Matches($text, $ipPattern)
    $mSec = [regex]::Matches($text, $secretPattern)
    if ($mIp.Count -gt 0 -or $mSec.Count -gt 0) {
        $hits += $mIp.Count + $mSec.Count
        if (-not $VerifyOnly) {
            $masked = [regex]::Replace($text, $ipPattern, '<PRIVATE_IP>')
            $masked = [regex]::Replace($masked, $secretPattern, '<REDACTED_TOKEN>')
            Set-Content -Path $f.FullName -Value $masked -Encoding UTF8 -NoNewline
        }
    }
}

Write-Output "MaskLogs checked=$($targets.Count) hits=$hits verifyOnly=$VerifyOnly"
if ($VerifyOnly -and $hits -gt 0) {
    exit 1
}
exit 0
