# Helper for Windows: evalctl 0.2.0 requires mode 0600 on credentials.json,
# which Windows cannot represent. Use the stored access token via EVALCTL_TOKEN
# and refresh it automatically when expired.
# Usage in PowerShell:  . .\evalctl_env.ps1

$env:EVALCTL_URL = "https://agents.aitalenthub.ru/api"
$path = "$env:USERPROFILE\.config\evalctl\credentials.json"
$creds = Get-Content $path -Raw | ConvertFrom-Json
$base = $env:EVALCTL_URL
if (-not $creds.PSObject.Properties[$base]) {
    Write-Error "No stored evalctl session for $base. Run: evalctl login"
    return
}
$entry = $creds.PSObject.Properties[$base].Value
$now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
if ([int]$entry.access_expires_at -le ($now + 30)) {
    $body = @{
        grant_type    = 'refresh_token'
        client_id     = $entry.client_id
        refresh_token = $entry.refresh_token
    }
    $refreshed = Invoke-RestMethod -Method Post -Uri $entry.token_endpoint -Body $body -ContentType 'application/x-www-form-urlencoded'
    $entry.access_token = $refreshed.access_token
    $entry.access_expires_at = [int][DateTimeOffset]::UtcNow.AddSeconds([int]$refreshed.expires_in).ToUnixTimeSeconds()
    if ($refreshed.refresh_token) {
        $entry.refresh_token = $refreshed.refresh_token
        if ($refreshed.refresh_expires_in) {
            $entry.refresh_expires_at = [int][DateTimeOffset]::UtcNow.AddSeconds([int]$refreshed.refresh_expires_in).ToUnixTimeSeconds()
        }
    }
    $creds | ConvertTo-Json -Depth 8 | Set-Content $path -Encoding utf8
}
$env:EVALCTL_TOKEN = $entry.access_token
