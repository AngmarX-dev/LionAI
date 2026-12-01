param(
  [Parameter(Mandatory=$true)][string]$ModelPath,
  [int]$Threads = 8,
  [int]$Context = 4096
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $ModelPath)) { throw "GGUF model not found: $ModelPath" }
llama-server -m $ModelPath --host 127.0.0.1 --port 8080 -t $Threads -c $Context
