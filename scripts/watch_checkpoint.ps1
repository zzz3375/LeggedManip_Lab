param(
    [Parameter(Mandatory = $true)][string]$RunDir,
    [Parameter(Mandatory = $true)][int]$Iter,
    [string]$LogPath = ''
)

# Wait for a training checkpoint (or for the training run to finish when -Iter 0).
# Used as a background watcher so the session is notified instead of busy-polling.

if ($Iter -gt 0) {
    $target = Join-Path $RunDir ("model_{0}.pt" -f $Iter)
    while (-not (Test-Path $target)) {
        Start-Sleep -Seconds 30
        if ($LogPath -and (Select-String -Path $LogPath -Pattern 'Training time:' -Quiet -ErrorAction SilentlyContinue)) {
            # training ended without reaching the requested iteration
            break
        }
    }
    if (Test-Path $target) { Write-Output "READY $target" } else { Write-Output "ENDED before model_$Iter" }
} else {
    while (-not (Select-String -Path $LogPath -Pattern 'Training time:' -Quiet -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 60
    }
    Write-Output "TRAINING FINISHED"
}