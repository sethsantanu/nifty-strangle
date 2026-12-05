# Registers a Windows scheduled task that starts the planner at 09:25 every weekday

# Run once:   powershell -ExecutionPolicy Bypass -File .\schedule_morning.ps1
# Remove:     Unregister-ScheduledTask -TaskName "Nifty strangle planner" -Confirm:$false
$bat = Join-Path $PSScriptRoot "run_app.bat"
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$bat`"" -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 9:25am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 8)
Register-ScheduledTask -TaskName "Nifty strangle planner" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Starts the Nifty strangle planner before the 09:30 entry" -Force
Write-Host "Scheduled: the planner starts at 09:25 Monday to Friday."
