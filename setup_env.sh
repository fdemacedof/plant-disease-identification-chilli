#!/bin/bash

# Nome do ambiente virtual
VENV_NAME=".venv"

echo "Limpando instalacoes anteriores..."
rm -rf $VENV_NAME

echo "Criando ambiente virtual (.venv)..."
python -m venv $VENV_NAME

echo "Ativando o ambiente..."
source $VENV_NAME/bin/activate

echo "Atualizando o pip..."
pip install --upgrade pip

# Verifica se o arquivo requirements.txt existe antes de instalar
if [ -f "requirements.txt" ]; then
    echo "Instalando dependencias a partir do requirements.txt..."
    pip install -r requirements.txt
else
    echo "Aviso: requirements.txt nao encontrado. Instalando dependencias base..."
    pip install ipykernel requests tqdm gdown opencv-python matplotlib tensorflow seaborn scikit-learn pandas
fi

echo "Registrando o Kernel no Jupyter..."
python -m ipykernel install --user --name=plant_disease_env --display-name "Python (Plant Disease)"

echo "--------------------------------------------------"
echo "Configuracao concluida com sucesso!"
echo "Para ativar o ambiente no terminal use: source $VENV_NAME/bin/activate"
echo "No seu Editor (VS Code/Jupyter), selecione o Kernel: 'Python (Plant Disease)'"
echo "--------------------------------------------------"