# Start Forward Pass: rebuild content if sources changed, then serve on http://127.0.0.1:18765
Set-Location $PSScriptRoot
$all = Join-Path $PSScriptRoot "content\all.json"
$newest = Get-ChildItem (Join-Path $PSScriptRoot "content_src\*.py") | Where-Object { $_.Name -notlike "_*" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not (Test-Path $all) -or ($newest -and $newest.LastWriteTime -gt (Get-Item $all).LastWriteTime)) {
    python tools\build.py --all --write
}
Start-Process "http://127.0.0.1:18765"
python server.py
