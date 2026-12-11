param(
    [switch]$DashboardOnly,
    [string]$Python = (Join-Path $PSScriptRoot 'venv\Scripts\python.exe')
)

$ErrorActionPreference = 'Stop'

function Test-LocalPort([int]$Port) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $client.Connect('127.0.0.1', $Port)
        return $true
    }
    catch [System.Net.Sockets.SocketException] {
        return $false
    }
    finally {
        $client.Dispose()
    }
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Create the Windows Python environment first with: python -m venv venv'
}
$Python = (Resolve-Path -LiteralPath $Python).Path

$services = @(
    @{ Name = 'mock_ehr';      Port = 8050; Module = 'discharge_ai.ehr_server.server' }
    @{ Name = 'mcp_primary';   Port = 8200; Module = 'discharge_ai.mcp_servers.primary_server' }
    @{ Name = 'mcp_secondary'; Port = 8201; Module = 'discharge_ai.mcp_servers.secondary_server' }
    @{ Name = 'extractor';     Port = 8100; Module = 'discharge_ai.agents.extractor' }
    @{ Name = 'validator';     Port = 8101; Module = 'discharge_ai.agents.validator' }
    @{ Name = 'normalizer';    Port = 8102; Module = 'discharge_ai.agents.normalizer' }
    @{ Name = 'summary';       Port = 8104; Module = 'discharge_ai.agents.summary' }
    @{ Name = 'rag_qa';        Port = 8105; Module = 'discharge_ai.agents.rag_qa' }
)
if (-not $DashboardOnly) {
    $services += @(
        @{ Name = 'monitor'; Port = 8103; Module = 'discharge_ai.agents.monitor' }
        @{ Name = 'host_ui'; Port = 8083; Module = 'discharge_ai.host.app' }
    )
}
$services += @{
    Name = 'dashboard'; Port = 8501; Module = 'streamlit'
    Arguments = @('run', 'discharge_ai/dashboard/streamlit_app.py',
        '--server.address', '127.0.0.1', '--server.port', '8501',
        '--server.headless', 'true', '--browser.gatherUsageStats', 'false')
}

$logDirectory = Join-Path $PSScriptRoot 'logs'
$started = [System.Collections.Generic.List[object]]::new()
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -m discharge_ai.common.llm --check-config
    if ($LASTEXITCODE -ne 0) {
        throw 'Complete the model configuration before starting the services.'
    }

    foreach ($service in $services) {
        if (Test-LocalPort $service.Port) {
            throw "Port $($service.Port) is already in use. Close the service using it and retry."
        }
    }
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null

    foreach ($service in $services) {
        $arguments = @('-X', 'utf8', '-m', $service.Module)
        if ($service.Arguments) {
            $arguments += $service.Arguments
        }
        $errorLog = Join-Path $logDirectory "$($service.Name).windows.err.log"
        $processOptions = @{
            FilePath = $Python
            ArgumentList = $arguments
            WorkingDirectory = $PSScriptRoot
            WindowStyle = 'Hidden'
            PassThru = $true
            RedirectStandardOutput = (Join-Path $logDirectory "$($service.Name).windows.log")
            RedirectStandardError = $errorLog
        }
        $process = Start-Process @processOptions
        $started.Add(@{ Process = $process; ErrorLog = $errorLog; Name = $service.Name })
        Write-Host "Starting $($service.Name) on port $($service.Port)"

        $deadline = (Get-Date).AddSeconds(60)
        while (-not (Test-LocalPort $service.Port)) {
            if ($process.HasExited -or (Get-Date) -ge $deadline) {
                throw "$($service.Name) did not start. See $errorLog"
            }
            Start-Sleep -Milliseconds 250
        }
    }

    Write-Host 'Streamlit is available at http://127.0.0.1:8501'
    if (-not $DashboardOnly) {
        Write-Host 'Gradio is available at http://127.0.0.1:8083'
    }
    Write-Host 'Keep this terminal open. Press Ctrl+C to stop the services.'
    while ($true) {
        foreach ($service in $started) {
            if ($service.Process.HasExited) {
                throw "$($service.Name) stopped. See $($service.ErrorLog)"
            }
        }
        Start-Sleep -Seconds 1
    }
}
finally {
    foreach ($service in $started) {
        if (-not $service.Process.HasExited) {
            # Windows venv Python can launch the real interpreter as a child.
            & taskkill.exe /PID $service.Process.Id /T /F 2>$null | Out-Null
        }
    }
    Pop-Location
}
