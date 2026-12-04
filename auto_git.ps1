$ErrorActionPreference = "Continue"

Write-Host "Automatic Git Sync Started..." -ForegroundColor Green

while ($true) {
    Start-Sleep -Seconds 5

    $status1 = @(git status --porcelain)
    if ($LASTEXITCODE -ne 0 -or $status1.Count -eq 0) {
        continue
    }

    Start-Sleep -Seconds 5

    $status2 = @(git status --porcelain)

    if (($status1 -join "`n") -ne ($status2 -join "`n")) {
        continue
    }

    git add -A

    if ($LASTEXITCODE -ne 0) {
        continue
    }

    git diff --cached --quiet

    if ($LASTEXITCODE -eq 0) {
        continue
    }

    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

    git commit -m "Auto-update: $timestamp"

    if ($LASTEXITCODE -eq 0) {
        git push origin HEAD

        if ($LASTEXITCODE -eq 0) {
            Write-Host "Successfully pushed to GitHub!" -ForegroundColor Green
        }
        else {
            Write-Host "Push failed. Check GitHub authentication." -ForegroundColor Red
        }
    }
}
