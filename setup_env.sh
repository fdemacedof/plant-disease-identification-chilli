#!/bin/bash

# Nome do ambiente virtual
VENV_NAME=".venv"

echo "Limpando instalações anteriores..."
rm -rf $VENV_NAME

echo "Criando ambiente virtual (.venv)..."
python -m venv $VENV_NAME

echo "Ativando o ambiente..."
source $VENV_NAME/bin/activate

echo "Atualizando o pip..."
pip install --upgrade pip

echo "Instalando dependências de infraestrutura e notebook..."
pip install ipykernel requests tqdm

echo "Instalando dependências de Ciência de Dados e Visão Computacional..."
# Inclui OpenCV, Matplotlib, TensorFlow, Seaborn e Scikit-Learn (conforme o notebook)
pip install opencv-python matplotlib tensorflow seaborn scikit-learn

echo "Registrando o Kernel no Jupyter..."
python -m ipykernel install --user --name=plant_disease_env --display-name "Python (Plant Disease)"

echo "--------------------------------------------------"
echo "Configuração concluída com sucesso!"
echo "Para ativar o ambiente no terminal use: source $VENV_NAME/bin/activate"
echo "No seu Editor (VS Code/Jupyter), selecione o Kernel: 'Python (Plant Disease)'"
echo "--------------------------------------------------"