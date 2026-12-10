param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    Write-Host 'Python environment is missing. Follow the installation steps in README.md.'
    exit 1
}
Push-Location -LiteralPath $projectRoot
try {
    & $pythonExe (Join-Path $projectRoot 'src\check_defense.py') --without-neural
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $address = 'http://localhost:8501/'
    # Probe the same IPv4 address as the server, without a slow IPv6 fallback.
    $healthAddress = 'http://127.0.0.1:8501/_stcore/health'
    $running = $false
    try { $running = (Invoke-WebRequest $healthAddress -UseBasicParsing -TimeoutSec 2).Content.Trim() -eq 'ok' } catch { }
    if (-not $running) {
        $outputLog = Join-Path $env:TEMP 'cs2_defense_streamlit.out.log'
        $errorLog = Join-Path $env:TEMP 'cs2_defense_streamlit.err.log'
        Start-Process -FilePath $pythonExe -ArgumentList @('-m','streamlit','run','app.py','--server.port','8501','--server.address','127.0.0.1','--server.headless','true') -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $outputLog -RedirectStandardError $errorLog | Out-Null
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            Start-Sleep -Milliseconds 500
            try { $running = (Invoke-WebRequest $healthAddress -UseBasicParsing -TimeoutSec 1).Content.Trim() -eq 'ok' } catch { }
            if ($running) { break }
        }
        if (-not $running) {
            Write-Host "Could not start the app. See $errorLog"
            exit 1
        }
    }
    if (-not $NoBrowser) { Start-Process $address }
    Write-Host "Project is ready: $address"
} finally {
    Pop-Location
}
