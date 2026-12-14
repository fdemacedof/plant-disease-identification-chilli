"""Mensagens bilíngues (pt-BR padrão, inglês opcional).

O idioma é resolvido nesta ordem: ``set_language()`` (flag ``--lang`` da CLI),
variável ``PLANTPIPE_LANG``, variável ``LANG`` (``en*`` → inglês) e, por fim, pt-BR.
"""

from __future__ import annotations

import os
import sys

SUPPORTED = ("pt_BR", "en")

_MESSAGES: dict[str, dict[str, str]] = {
    # --- genéricas ---
    "error": {"pt_BR": "Erro: {msg}", "en": "Error: {msg}"},
    "warning": {"pt_BR": "Aviso: {msg}", "en": "Warning: {msg}"},
    "file_not_found": {"pt_BR": "arquivo não encontrado: {path}", "en": "file not found: {path}"},
    "dir_not_found": {
        "pt_BR": "diretório não encontrado: {path}",
        "en": "directory not found: {path}",
    },
    "invalid_yaml": {
        "pt_BR": "YAML inválido em {path}: {detail}",
        "en": "invalid YAML in {path}: {detail}",
    },
    # --- registro de rótulos ---
    "registry_invalid": {
        "pt_BR": "registro de rótulos inválido ({path}): {detail}",
        "en": "invalid label registry ({path}): {detail}",
    },
    "registry_unknown_task": {
        "pt_BR": "tarefa '{task}' não existe em {path}. Disponíveis: {available}",
        "en": "task '{task}' not found in {path}. Available: {available}",
    },
    # --- download ---
    "download_skip": {
        "pt_BR": "{file}: já extraído, nada a fazer.",
        "en": "{file}: already extracted, nothing to do.",
    },
    "download_start": {"pt_BR": "Baixando {file}...", "en": "Downloading {file}..."},
    "download_local": {
        "pt_BR": "{file}: usando arquivo já presente em disco.",
        "en": "{file}: using archive already on disk.",
    },
    "download_failed": {
        "pt_BR": (
            "falha ao baixar {file}: {detail}\n"
            "  Baixe manualmente de {url} e salve como:\n  {path}\n"
            "  Depois execute o comando novamente."
        ),
        "en": (
            "failed to download {file}: {detail}\n"
            "  Download it manually from {url} and save it as:\n  {path}\n"
            "  Then run the command again."
        ),
    },
    "checksum_mismatch": {
        "pt_BR": "SHA-256 de {file} não confere (esperado {expected}, obtido {actual}).",
        "en": "SHA-256 of {file} does not match (expected {expected}, got {actual}).",
    },
    "checksum_unset": {
        "pt_BR": "{file} sem SHA-256 no arquivo de fonte; registre: sha256: {actual}",
        "en": "{file} has no SHA-256 in the source file; record it: sha256: {actual}",
    },
    "extract_start": {"pt_BR": "Extraindo {file}...", "en": "Extracting {file}..."},
    "download_done": {"pt_BR": "Dados prontos em {path}", "en": "Data ready at {path}"},
    # --- preparação do dataset ---
    "prepare_scanning": {
        "pt_BR": "Varrendo {path}...",
        "en": "Scanning {path}...",
    },
    "prepare_found": {
        "pt_BR": "{n_images} imagens em {n_folders} pastas de classe ({n_ignored} outros arquivos ignorados).",
        "en": "{n_images} images in {n_folders} class folders ({n_ignored} other files ignored).",
    },
    "prepare_unmatched": {
        "pt_BR": (
            "pastas sem classe correspondente no registro '{registry}' (tarefa '{task}'):\n{details}\n"
            "  Adicione o nome como alias da classe correta ou liste-o em 'ignore_folders'."
        ),
        "en": (
            "folders with no matching class in registry '{registry}' (task '{task}'):\n{details}\n"
            "  Add the name as an alias of the right class or list it under 'ignore_folders'."
        ),
    },
    "prepare_suggestion": {"pt_BR": "você quis dizer '{id}'?", "en": "did you mean '{id}'?"},
    "prepare_validating": {
        "pt_BR": "Validando e calculando hash de {n} imagens...",
        "en": "Validating and hashing {n} images...",
    },
    "prepare_missing_class": {
        "pt_BR": "classe '{id}' do registro não tem imagens neste dataset e ficará de fora.",
        "en": "registry class '{id}' has no images in this dataset and will be left out.",
    },
    "prepare_excluded": {
        "pt_BR": "{n} imagens excluídas (detalhes em {path}): {summary}",
        "en": "{n} images excluded (details in {path}): {summary}",
    },
    "prepare_group_nomatch": {
        "pt_BR": "{n} imagens não casaram com a regex de grupo e formam grupos individuais (ex.: {example}).",
        "en": "{n} images did not match the group regex and form single-image groups (e.g. {example}).",
    },
    "prepare_group_csv_missing": {
        "pt_BR": "{n} imagens ausentes no CSV de grupos formam grupos individuais (ex.: {example}).",
        "en": "{n} images missing from the group CSV form single-image groups (e.g. {example}).",
    },
    "prepare_done": {
        "pt_BR": "Dataset '{name}' preparado em {path}",
        "en": "Dataset '{name}' prepared at {path}",
    },
    "prepare_empty": {
        "pt_BR": "nenhuma imagem válida restou após a validação.",
        "en": "no valid images left after validation.",
    },
    "prepare_too_few_classes": {
        "pt_BR": "são necessárias ao menos 2 classes com imagens; encontrada(s): {classes}",
        "en": "at least 2 classes with images are required; found: {classes}",
    },
    # --- treino ---
    "invalid_override": {
        "pt_BR": "override inválido '{value}': use chave.aninhada=valor (ex.: training.batch_size=16)",
        "en": "invalid override '{value}': use nested.key=value (e.g. training.batch_size=16)",
    },
    "unknown_backbone": {
        "pt_BR": "backbone desconhecido '{name}'. Disponíveis: {available}",
        "en": "unknown backbone '{name}'. Available: {available}",
    },
    "mlflow_missing": {
        "pt_BR": "MLflow não instalado. Instale com: ./setup_env.sh --mlflow (ou uv sync --extra mlflow)",
        "en": "MLflow is not installed. Install it with: ./setup_env.sh --mlflow (or uv sync --extra mlflow)",
    },
    "registry_changed": {
        "pt_BR": "o registro {path} mudou desde a preparação do dataset; considere preparar novamente.",
        "en": "registry {path} changed since the dataset was prepared; consider preparing it again.",
    },
    "train_start": {
        "pt_BR": "Treinando '{name}' em {gpus}. Saída: {run_dir}",
        "en": "Training '{name}' on {gpus}. Output: {run_dir}",
    },
    "train_stage": {
        "pt_BR": "Estágio '{stage}': até {epochs} épocas, taxa de aprendizado {lr}, {params} parâmetros treináveis",
        "en": "Stage '{stage}': up to {epochs} epochs, learning rate {lr}, {params} trainable parameters",
    },
    "train_done": {
        "pt_BR": "Concluído em {duration}. Melhor época: {epoch} (validação: acurácia {acc}, perda {loss}). Modelo em {run_dir}",
        "en": "Done in {duration}. Best epoch: {epoch} (validation: accuracy {acc}, loss {loss}). Model at {run_dir}",
    },
    # --- avaliação ---
    "eval_unknown_classes": {
        "pt_BR": "o dataset tem classes que o modelo '{model}' não conhece: {classes}",
        "en": "the dataset has classes unknown to model '{model}': {classes}",
    },
    "eval_empty_split": {
        "pt_BR": "a divisão '{split}' do dataset '{dataset}' está vazia.",
        "en": "split '{split}' of dataset '{dataset}' is empty.",
    },
    "eval_start": {
        "pt_BR": "Avaliando '{model}' em {dataset}/{split} ({n} imagens)...",
        "en": "Evaluating '{model}' on {dataset}/{split} ({n} images)...",
    },
    "eval_done": {
        "pt_BR": "Acurácia {acc} (IC 95%: {lo}–{hi}), F1 macro {f1}. Relatório em {path}",
        "en": "Accuracy {acc} (95% CI: {lo}–{hi}), macro F1 {f1}. Report at {path}",
    },
    # --- progresso ---
    "progress_images": {"pt_BR": "Imagens", "en": "Images"},
    "progress_epochs": {"pt_BR": "Treino (épocas)", "en": "Training (epochs)"},
    "progress_batches": {"pt_BR": "  época {epoch}", "en": "  epoch {epoch}"},
    "progress_predict": {"pt_BR": "Predição", "en": "Predicting"},
    "train_epoch": {
        "pt_BR": "Época {epoch}/{total} [{stage}] acurácia {acc} | validação: acurácia {val_acc}, perda {val_loss}",
        "en": "Epoch {epoch}/{total} [{stage}] accuracy {acc} | validation: accuracy {val_acc}, loss {val_loss}",
    },
    # --- divisão ---
    "split_invalid_ratios": {
        "pt_BR": "proporções de divisão inválidas {ratios}: devem ser >= 0, somar 1 e ter treino e validação > 0.",
        "en": "invalid split ratios {ratios}: must be >= 0, sum to 1, with train and val > 0.",
    },
    "split_few_groups": {
        "pt_BR": "classe '{label}' tem só {n} grupo(s); alguma divisão ficará sem exemplos dela.",
        "en": "class '{label}' has only {n} group(s); some split will have no examples of it.",
    },
    "split_empty_class": {
        "pt_BR": "classe '{label}' ficou sem exemplos em: {splits}.",
        "en": "class '{label}' has no examples in: {splits}.",
    },
    "split_mixed_groups": {
        "pt_BR": "{n} grupo(s) contêm mais de uma classe; cada grupo vai inteiro para a divisão da sua classe majoritária.",
        "en": "{n} group(s) contain more than one class; each whole group goes to the split of its majority class.",
    },
}

_current: str | None = None


def _normalize(lang: str | None) -> str | None:
    if not lang:
        return None
    lang = lang.strip().replace("-", "_")
    if lang.lower().startswith("en"):
        return "en"
    if lang.lower().startswith("pt"):
        return "pt_BR"
    return None


def set_language(lang: str | None) -> None:
    global _current
    _current = _normalize(lang)


def get_language() -> str:
    if _current:
        return _current
    return (
        _normalize(os.environ.get("PLANTPIPE_LANG"))
        or ("en" if (os.environ.get("LANG") or "").lower().startswith("en") else None)
        or "pt_BR"
    )


def t(key: str, **kwargs: object) -> str:
    entry = _MESSAGES.get(key)
    if entry is None:
        return key
    template = entry.get(get_language()) or entry["pt_BR"]
    return template.format(**kwargs)


def _emit(text: str, file: object) -> None:
    # tqdm.write apaga e redesenha barras de progresso ativas em volta da mensagem
    from tqdm import tqdm

    tqdm.write(text, file=file)


def say(key: str, **kwargs: object) -> None:
    _emit(t(key, **kwargs), sys.stdout)


def warn(key: str, **kwargs: object) -> None:
    _emit(t("warning", msg=t(key, **kwargs)), sys.stderr)


class PlantpipeError(Exception):
    """Erro de uso/dados com mensagem traduzida; a CLI o exibe sem traceback."""

    def __init__(self, key: str, **kwargs: object) -> None:
        self.key = key
        self.kwargs = kwargs
        super().__init__(t(key, **kwargs))

    def __str__(self) -> str:  # retraduz caso o idioma mude após a criação
        return t(self.key, **self.kwargs)
