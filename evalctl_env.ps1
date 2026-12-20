# Helper for Windows: evalctl 0.2.0 requires mode 0600 on credentials.json,
# which Windows cannot represent. Use the stored access token via EVALCTL_TOKEN
# so read-only commands work without touching the credentials file.
# Usage in PowerShell:  . .\evalctl_env.ps1

$env:EVALCTL_URL = "https://agents.aitalenthub.ru/api"
$credentials = Get-Content "$env:USERPROFILE\.config\evalctl\credentials.json" -Raw | ConvertFrom-Json
$base = $env:EVALCTL_URL
if ($credentials.PSObject.Properties[$base]) {
    $env:EVALCTL_TOKEN = $credentials.PSObject.Properties[$base].Value.access_token
} else {
    Write-Error "No stored evalctl session for $base. Run: evalctl login"
}
