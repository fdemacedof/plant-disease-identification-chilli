
# Identificação de Doenças e Fenologia em Pimenteiras (Chili)

Este projeto apresenta uma solução de Visão Computacional baseada em Deep Learning para o monitoramento automatizado de pimenteiras (*Capsicum annuum*). O objetivo principal é desenvolver um sistema capaz de realizar duas tarefas críticas para a gestão agrícola:

1.  **Diagnóstico Fitossanitário:** Identificação automática de doenças foliares, permitindo intervenção rápida e redução de perdas.
2.  **Monitoramento Fenológico:** Classificação precisa dos estágios de crescimento e maturação dos frutos, essencial para a previsão de colheita.

A implementação utiliza a arquitetura **MobileNetV2** via Transfer Learning, priorizando eficiência computacional e precisão. O pipeline foi estruturado para ser agnóstico ao ambiente de execução, garantindo reprodutibilidade tanto em máquinas locais quanto em servidores de nuvem.

## Arquitetura do Projeto

A organização do repositório segue princípios de engenharia de software para separar dados, modelos e código:

```text
├── data/                   # Armazenamento local dos datasets (gerenciado automaticamente)
│   └── mendeley_chilli/    # Dados brutos extraídos (Doenças e Crescimento)
├── models/                 # Artefatos dos modelos treinados (.keras)
├── .venv/                  # Ambiente virtual isolado (ignorado pelo Git)
├── train_models.ipynb      # Notebook principal de treino e avaliação
├── setup_env.sh            # Script de configuração automática (Infra as Code)
├── requirements.txt        # Lista de dependências (TensorFlow, OpenCV, etc.)
├── .gitignore              # Regras de exclusão do Git
└── README.md               # Documentação técnica
```

## Configuração e Execução

O projeto utiliza um ambiente virtual Python para isolar as dependências e evitar conflitos com o sistema operacional.

### Pré-requisitos
* Python 3.10 ou superior
* Git instalado

### Instruções de Instalação

1.  **Clonar o repositório:**
    ```bash
    git clone [https://github.com/seu-usuario/plant-disease-identification.git](https://github.com/seu-usuario/plant-disease-identification.git)
    cd plant-disease-identification
    ```

2.  **Configurar o Ambiente:**

    **Opção A: Linux / macOS (Automático)**
    Execute o script de automação que cria o ambiente e instala as dependências:
    ```bash
    chmod +x setup_env.sh
    ./setup_env.sh
    ```

    **Opção B: Windows (Manual)**
    No PowerShell ou CMD, execute os comandos abaixo sequencialmente:
    ```powershell
    # 1. Cria o ambiente virtual
    python -m venv .venv

    # 2. Ativa o ambiente
    .venv\Scripts\Activate

    # 3. Instala as dependências
    pip install -r requirements.txt

    # 4. Registra o kernel no Jupyter
    python -m ipykernel install --user --name=plant_disease_env --display-name "Python (Plant Disease)"
    ```

3.  **Executar o Treinamento:**
    Com o ambiente ativo, inicie o Jupyter:
    ```bash
    # Se estiver no Windows e ainda não tiver ativado
    .venv\Scripts\Activate
    
    # Inicia o Jupyter (ou abra via VS Code)
    jupyter lab
    ```
    *Abra o notebook `train_models.ipynb` e selecione o Kernel **"Python (Plant Disease)"**.*
    
    *Nota: O script verifica a existência dos dados e realiza o download automaticamente na primeira execução.*

## Metodologia

A abordagem técnica baseia-se em **Transfer Learning** para aproveitar a extração de características visuais pré-treinadas em grandes bases de dados (ImageNet):

1.  **Modelo Base:** MobileNetV2 (inicialmente com pesos congelados).
2.  **Fine-Tuning:** Descongelamento seletivo das camadas superiores para refinar os pesos especificamente para as texturas de folhas e frutos de pimenteira.
3.  **Otimização de Pipeline:** Utilização de `tf.data.AUTOTUNE` com estratégias de *Caching* e *Prefetching* para eliminar gargalos de I/O durante o treinamento.

## Análise de Resultados

As tabelas abaixo apresentam o desempenho detalhado dos modelos no conjunto de validação.

### 1. Modelo de Saúde (Doenças)
* **Acurácia Global:** 90%

| Classe | Precision | Recall | F1-Score | Suporte |
| :--- | :--- | :--- | :--- | :--- |
| **Bacterial Spot** | 0.95 | 0.56 | 0.71 | 32 |
| **Cercospora Leaf Spot** | 0.88 | 0.85 | 0.87 | 27 |
| **Curl Virus** | 0.98 | 0.97 | 0.97 | 100 |
| **Healthy Leaf** | 0.90 | 0.96 | 0.92 | 90 |
| **Nutrition Deficiency** | 0.81 | 0.99 | 0.89 | 88 |
| **White Spot** | 1.00 | 0.71 | 0.83 | 34 |
| *Macro Avg* | 0.92 | 0.84 | 0.87 | 371 |
| *Weighted Avg* | 0.91 | 0.90 | 0.90 | 371 |

**Análise:** O modelo demonstrou alta robustez na detecção de viroses (*Curl Virus*) e deficiências nutricionais. Observou-se um comportamento conservador na identificação de *Bacterial Spot* (Recall de 0.56), indicando uma oportunidade para refinamento futuro no balanceamento desta classe específica.

### 2. Modelo de Fenologia (Estágios de Crescimento)
* **Acurácia Global:** 98%

| Classe | Precision | Recall | F1-Score | Suporte |
| :--- | :--- | :--- | :--- | :--- |
| **Dry chili** | 1.00 | 1.00 | 1.00 | 76 |
| **Flower** | 1.00 | 1.00 | 1.00 | 75 |
| **Green Chili** | 1.00 | 0.95 | 0.97 | 59 |
| **Red Chili** | 0.93 | 0.97 | 0.95 | 39 |
| **Rotten Chili** | 0.96 | 0.97 | 0.96 | 93 |
| *Macro Avg* | 0.98 | 0.98 | 0.98 | 342 |
| *Weighted Avg* | 0.98 | 0.98 | 0.98 | 342 |

**Análise:** A distinção entre os estágios vegetativos e reprodutivos apresentou precisão quase perfeita, com métricas acima de 95% para todas as classes, validando a eficácia da arquitetura escolhida para a tarefa de monitoramento de maturação.

## Créditos e Fonte dos Dados

Os dados utilizados para o desenvolvimento deste projeto são públicos e foram originalmente disponibilizados por **Piyush Kumar** via Mendeley Data.

* **Fonte Original:** [Chili plant disease and growth stage dataset](https://data.mendeley.com/datasets/p9z4j69k32/1)
* **DOI:** `10.17632/p9z4j69k32.1`
