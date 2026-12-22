# Fetch the pinned llama.cpp build, Ollama and the test models. Run from the repo root.
$ErrorActionPreference = 'Stop'
$tag = 'b13101'
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$tag"
New-Item -ItemType Directory -Force bin, models | Out-Null
foreach ($f in "llama-$tag-bin-win-cuda-13.5-x64.zip", 'cudart-llama-bin-win-cuda-13.5-x64.zip') {
    curl.exe -L -o "bin\$f" "$base/$f"
    Expand-Archive -Force "bin\$f" bin
    Remove-Item "bin\$f"
}
$models = @{
    'OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf' = 'https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main'
    'Qwen3-0.6B-Q8_0.gguf'                  = 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main'
}
foreach ($m in $models.Keys) {
    if (-not (Test-Path "models\$m")) { curl.exe -L -o "models\$m" "$($models[$m])/$m" }
}
# Ollama, only for notebook 17
if (-not (Test-Path 'bin\ollama\ollama.exe')) {
    curl.exe -L -o 'bin\ollama.zip' 'https://github.com/ollama/ollama/releases/download/v0.40.25/ollama-windows-amd64.zip'
    Expand-Archive -Force 'bin\ollama.zip' 'bin\ollama'
    Remove-Item 'bin\ollama.zip'
}
& .\bin\llama-cli.exe --version
