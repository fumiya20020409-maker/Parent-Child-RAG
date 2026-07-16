$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8       = "1"
$env:HF_HUB_OFFLINE   = "1"
Set-Location $PSScriptRoot
python main.py
