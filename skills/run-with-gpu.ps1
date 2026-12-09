[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $ScriptPath,
    [Parameter(Mandatory)][AllowEmptyString()][string[]] $TaskArgs
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
try {
    $pythonExe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
    $gate = [Threading.Mutex]::new($false, 'Local\OrcaLocalWorkloadsGPU')
    try {
        $waitSeconds = if ($env:HARNESS_GPU_TASK_WAIT_SECONDS) { [double]$env:HARNESS_GPU_TASK_WAIT_SECONDS } else { 1800 }
        $acquired = $false
        try { $acquired = $gate.WaitOne([TimeSpan]::FromSeconds($waitSeconds)) } catch [Threading.AbandonedMutexException] { $acquired = $true }
        if (-not $acquired) { throw "GPU task queue wait exceeded $waitSeconds s: another harness task holds the GPU" }
        try {
            $ownerFile = Join-Path (Split-Path $ScriptPath) '.runs/gpu-active.txt'
            if (Test-Path -LiteralPath $ownerFile) { throw "Prior GPU task needs verification: $ownerFile" }
            $owner = [IO.File]::Open($ownerFile, 'CreateNew', 'Write', 'None')
            try {
                $bytes = [Text.Encoding]::UTF8.GetBytes("$PID $env:HARNESS_GATEWAY_TRACES")
                $owner.Write($bytes, 0, $bytes.Length)
            } finally { $owner.Dispose() }
            $global:LASTEXITCODE = 1
            & $pythonExe $ScriptPath @TaskArgs
            $taskExit = $LASTEXITCODE
            Remove-Item -LiteralPath $ownerFile
        } finally { $gate.ReleaseMutex() }
    } finally { $gate.Dispose() }
} catch {
    Write-Error -ErrorRecord $_ -ErrorAction Continue
    exit 1
}
exit $taskExit
