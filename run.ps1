# Запуск бота с авто-перезапуском (Windows)
Set-Location $PSScriptRoot
while ($true) {
    & .\.venv\Scripts\python.exe -m bot.main
    Write-Host "Бот упал, перезапуск через 2 с..."; Start-Sleep 2
}
