param(
  [Parameter(Mandatory=$true)][string]$ModelPath,
  [int]$Threads = 8,
  [int]$Context = 4096,
  [int]$Port = 8080
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
  throw "GGUF model not found: $ModelPath"
}
if ($Threads -lt 1) { throw "Threads must be at least 1." }
if ($Context -lt 512) { throw "Context must be at least 512 tokens." }
if ($Port -lt 1 -or $Port -gt 65535) { throw "Port must be between 1 and 65535." }
Write-Host "Starting LionAI runtime: CPU threads=$Threads, context=$Context, port=$Port"
llama-server -m $ModelPath --host 127.0.0.1 --port $Port -t $Threads -c $Context --n-gpu-layers 0
