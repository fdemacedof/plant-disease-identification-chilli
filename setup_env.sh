#!/usr/bin/env bash
# Configura o ambiente do projeto com uv e verifica a GPU.
# Sets up the project environment with uv and checks the GPU.
#
# Uso / Usage: ./setup_env.sh [--mlflow] [--kernel] [--lang pt|en]
#   --mlflow   instala o rastreamento de experimentos MLflow / installs MLflow tracking
#   --kernel   registra o kernel Jupyter "Python (plantpipe)" / registers the Jupyter kernel
set -euo pipefail
cd "$(dirname "$0")"

WITH_MLFLOW=0
WITH_KERNEL=0
LANG_CODE="pt"
case "${LANG:-}" in en*) LANG_CODE="en" ;; esac

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mlflow) WITH_MLFLOW=1 ;;
        --kernel) WITH_KERNEL=1 ;;
        --lang) LANG_CODE="${2:-pt}"; shift ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) echo "Opção desconhecida / unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

# msg <pt-BR> <en>
msg() { if [[ "$LANG_CODE" == "en" ]]; then echo "$2"; else echo "$1"; fi; }

if ! command -v uv >/dev/null 2>&1; then
    msg "Erro: 'uv' não encontrado. Instale com:" "Error: 'uv' not found. Install it with:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    msg "Mais opções: https://docs.astral.sh/uv/getting-started/installation/" \
        "More options: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi

SYNC_ARGS=(--all-groups)
[[ $WITH_MLFLOW -eq 1 ]] && SYNC_ARGS+=(--extra mlflow)

msg "Instalando dependências (Python e bibliotecas CUDA podem ser baixados na primeira vez)..." \
    "Installing dependencies (Python and CUDA libraries may be downloaded the first time)..."
uv sync "${SYNC_ARGS[@]}"

if [[ $WITH_KERNEL -eq 1 ]]; then
    msg "Registrando o kernel Jupyter..." "Registering the Jupyter kernel..."
    uv run python -m ipykernel install --user --name=plantpipe --display-name "Python (plantpipe)"
fi

msg "Verificando TensorFlow e GPU..." "Checking TensorFlow and GPU..."
GPU_COUNT=$(TF_CPP_MIN_LOG_LEVEL=3 uv run python -c \
    "import tensorflow as tf; print(len(tf.config.list_physical_devices('GPU')))" 2>/dev/null | tail -1)

echo "--------------------------------------------------"
if [[ "${GPU_COUNT:-0}" -gt 0 ]]; then
    msg "OK: $GPU_COUNT GPU(s) detectada(s)." "OK: $GPU_COUNT GPU(s) detected."
else
    msg "Aviso: nenhuma GPU detectada; o treinamento usará a CPU (bem mais lento)." \
        "Warning: no GPU detected; training will run on the CPU (much slower)."
    msg "Verifique o driver NVIDIA com 'nvidia-smi'." "Check the NVIDIA driver with 'nvidia-smi'."
fi
msg "Ambiente pronto. Use 'uv run plantpipe --help' ou 'source .venv/bin/activate'." \
    "Environment ready. Use 'uv run plantpipe --help' or 'source .venv/bin/activate'."
echo "--------------------------------------------------"
