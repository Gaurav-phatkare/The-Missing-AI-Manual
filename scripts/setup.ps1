# Fetch the pinned llama.cpp build and test model. Run from the repo root.
$ErrorActionPreference = 'Stop'
$tag = 'b13101'
$base = "https://github.com/ggml-org/llama.cpp/releases/download/$tag"
New-Item -ItemType Directory -Force bin, models | Out-Null
foreach ($f in "llama-$tag-bin-win-cuda-13.5-x64.zip", 'cudart-llama-bin-win-cuda-13.5-x64.zip') {
    curl.exe -L -o "bin\$f" "$base/$f"
    Expand-Archive -Force "bin\$f" bin
    Remove-Item "bin\$f"
}
$model = 'OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf'
if (-not (Test-Path "models\$model")) {
    curl.exe -L -o "models\$model" "https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/$model"
}
& .\bin\llama-cli.exe --version
