
# Identificação de Doenças e Fenologia em Pimenteiras (Chili)

Este projeto apresenta uma solução de Visão Computacional baseada em Deep Learning para o monitoramento automatizado de pimenteiras (*Capsicum annuum*). O objetivo principal é desenvolver um sistema capaz de realizar duas tarefas críticas para a gestão agrícola:

1.  **Diagnóstico Fitossanitário:** Identificação automática de doenças foliares, permitindo intervenção rápida e redução de perdas.
2.  **Monitoramento Fenológico:** Classificação precisa dos estágios de crescimento e maturação dos frutos, essencial para a previsão de colheita.

A implementação utiliza a arquitetura **MobileNetV2** via Transfer Learning, priorizando eficiência computacional e precisão. O pipeline foi estruturado para ser agnóstico ao ambiente de execução, garantindo reprodutibilidade tanto em máquinas locais quanto em servidores de nuvem.

## Arquitetura do Projeto

A organização do repositório segue princípios de engenharia de software para separar dados, modelos e código:

```text
├── data/                   # Datasets locais (baixados automaticamente, ignorados pelo Git)
├── models/                 # Modelos treinados (.keras, ignorados pelo Git)
├── src/plantpipe/          # Pacote Python do pipeline de treinamento
├── train_models.ipynb      # Notebook de treino e avaliação (será convertido em exemplo)
├── pyproject.toml          # Metadados e dependências do projeto
├── uv.lock                 # Versões exatas de todas as dependências (reprodutibilidade)
├── setup_env.sh            # Configuração automática do ambiente (Linux/macOS)
└── README.md               # Documentação técnica
```

## Configuração e Execução

As dependências são gerenciadas com [uv](https://docs.astral.sh/uv/), que instala a versão correta do Python e reproduz exatamente as versões registradas em `uv.lock`.

### Pré-requisitos
* [uv](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
* Git
* Opcional: GPU NVIDIA com driver recente (as bibliotecas CUDA são instaladas pelo próprio uv, apenas no Linux)

### Instalação

1.  **Clonar o repositório:**
    ```bash
    git clone https://github.com/seu-usuario/plant-disease-identification.git
    cd plant-disease-identification
    ```

2.  **Configurar o ambiente:**

    **Linux / macOS:**
    ```bash
    ./setup_env.sh              # ambiente base + ferramentas de desenvolvimento e notebook
    ./setup_env.sh --mlflow     # inclui o rastreamento de experimentos com MLflow
    ./setup_env.sh --kernel     # registra o kernel Jupyter "Python (plantpipe)"
    ```
    O script verifica ao final se o TensorFlow detectou a GPU. Mensagens em inglês: `--lang en`.

    **Windows (PowerShell):**
    ```powershell
    uv sync --all-groups
    uv run python -m ipykernel install --user --name=plantpipe --display-name "Python (plantpipe)"
    ```
    *O TensorFlow não oferece suporte nativo a GPU no Windows; use o WSL2 para treinar com GPU.*

3.  **Executar o treinamento:**
    Abra `train_models.ipynb` no VS Code (ou com `uv run --with jupyterlab jupyter lab`) e selecione o kernel **"Python (plantpipe)"** ou o ambiente `.venv`.

    *Nota: o notebook verifica a existência dos dados e realiza o download automaticamente na primeira execução.*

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

## Licenças

Esta seção consolida **todas** as licenças que incidem sobre o projeto: código próprio, dados de treinamento, pesos pré-treinados e dependências.

### Resumo

| Componente | Licença | Uso comercial | Obrigação |
| :--- | :--- | :--- | :--- |
| Código deste repositório | [Apache-2.0](LICENSE) | Permitido | Manter aviso de copyright e NOTICE |
| Dataset de pimenteira (*Capsicum*) | CC BY 4.0 | Permitido | Atribuição |
| Dataset de cabaça/abobrinha/mamão | CC BY 4.0 | Permitido | Atribuição |
| Pesos MobileNetV2 (arquivo Keras) | Apache-2.0 | Permitido | Atribuição |
| Pesos MobileNetV2 (origem ImageNet) | Termos do ImageNet | **Restrito** | Ver ressalva abaixo |
| Dependências Python | Apache-2.0 / BSD / MIT / PSF / MPL-2.0 | Permitido | Avisos de licença na redistribuição |

### 1. Código

Distribuído sob a [Apache License 2.0](LICENSE). Permite uso, modificação e redistribuição, inclusive comercial, mediante manutenção do aviso de copyright, e inclui concessão expressa de patentes.

### 2. Dados de treinamento

Os datasets **não são redistribuídos** neste repositório — o notebook os obtém sob demanda. Ambos estão sob [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/), que permite uso, redistribuição e adaptação para qualquer fim, inclusive comercial, **desde que mantida a atribuição**.

#### 2.1. Pimenteira — doenças foliares e fenologia

* **Fonte:** [Chili Plant Leaf Disease and Growth Stage Dataset from Bangladesh](https://data.mendeley.com/datasets/w9mr3vf56s/1)
* **DOI:** `10.17632/w9mr3vf56s.1` · Versão 1, 19/02/2025
* **Autores:** Md Asraful Sharker Nirob, A K M Fazlul Kobir Siam, Prayma Bishshash, Md Assaduzzaman — Daffodil International University
* **Licença:** CC BY 4.0
* **Espécie:** *Capsicum annuum*
* **Composição:** 1.856 imagens originais para doenças (6 classes) e 1.714 para estágios de crescimento (5 classes)
* **Coleta:** Charpolisha, Jamalpur (Bangladesh), out/2024–fev/2025, sob supervisão de especialista agrícola

#### 2.2. Cabaça, abobrinha e mamão — doenças foliares

* **Fonte:** [A Combined Dataset of Bottle Gourd, Zucchini, and Papaya Leaf Diseases for Machine Learning and Deep Learning Applications](https://data.mendeley.com/datasets/c34t55y9gj/2)
* **DOI:** `10.17632/c34t55y9gj.2` · Versão 2, 17/12/2025
* **Autores:** Md Masum Billah, Md Anisur Rahman, Mohammad Shorif Uddin — Daffodil International University e Jahangirnagar University (o `README.txt` do pacote lista também Saifuddin Sagor, ausente da página do Mendeley)
* **Licença:** CC BY 4.0
* **Espécies:** cabaça/porongo (*Lagenaria siceraria*), abobrinha (*Cucurbita pepo*) e mamão (*Carica papaya*)
* **Composição declarada:** 2.144 imagens originais em 23 classes (8 de cabaça, 9 de abobrinha, 6 de mamão), além de um pacote aumentado à parte (~1.000 por classe)
* **Composição verificada:** 2.182 imagens originais (1.118 cabaça + 626 abobrinha + 438 mamão), 38 a mais que o declarado. Captura com SONY ALPHA 7 II, validação por 3 agrônomos seniores.

### 3. Pesos pré-treinados (MobileNetV2 / ImageNet)

O notebook instancia `MobileNetV2` com `weights='imagenet'`. O arquivo de pesos distribuído pelo Keras está sob **Apache-2.0**, porém foi treinado sobre o ImageNet, cujos termos originais restringem o uso a **pesquisa não comercial**. Para fins acadêmicos não há impedimento; para uso comercial, esta é a dependência que exige análise jurídica prévia.

### 4. Dependências Python

Todas as dependências declaradas em `pyproject.toml` são de licença permissiva — Apache-2.0 (TensorFlow, Keras, OpenCV, requests), BSD (NumPy, SciPy, pandas, scikit-learn, seaborn), MIT (Pillow, gdown, Rich) e PSF (Matplotlib). **Nenhuma é GPL ou AGPL**, portanto não há efeito copyleft sobre o código deste projeto.

Dois pacotes são MPL-2.0 (`certifi` e `tqdm`), copyleft fraco restrito aos arquivos do próprio pacote, sem obrigação sobre código que apenas os importa.

> **Ressalva para redistribuição de binários:** as *wheels* de `opencv-python` e `pyzmq` publicadas no PyPI embutem bibliotecas sob LGPL (FFmpeg e libzmq, respectivamente). O uso convencional via `pip` não gera obrigações, mas a distribuição de imagens Docker ou binários empacotados exige incluir os avisos dessas licenças.

## Créditos e Como Citar

Os dados são de autoria de terceiros e seu uso neste projeto se dá sob CC BY 4.0. Qualquer trabalho derivado deve citar as fontes originais:

```bibtex
@misc{nirob2025chili,
  author       = {Nirob, Md Asraful Sharker and Siam, A K M Fazlul Kobir
                  and Bishshash, Prayma and Assaduzzaman, Md},
  title        = {Chili Plant Leaf Disease and Growth Stage Dataset from Bangladesh},
  year         = {2025},
  publisher    = {Mendeley Data},
  version      = {V1},
  doi          = {10.17632/w9mr3vf56s.1},
  howpublished = {\url{https://data.mendeley.com/datasets/w9mr3vf56s/1}}
}

@misc{billah2025combined,
  author       = {Billah, Md Masum and Rahman, Md Anisur and Uddin, Mohammad Shorif},
  title        = {A Combined Dataset of Bottle Gourd, Zucchini, and Papaya Leaf Diseases
                  for Machine Learning and Deep Learning Applications},
  year         = {2025},
  publisher    = {Mendeley Data},
  version      = {V2},
  doi          = {10.17632/c34t55y9gj.2},
  howpublished = {\url{https://data.mendeley.com/datasets/c34t55y9gj/2}}
}
```

> **Nota sobre o download:** o notebook obtém a base de pimenteira a partir de um espelho no Google Drive por conveniência de banda. O conteúdo corresponde aos pacotes *Original Dataset* do DOI acima, que permanece a fonte canônica e deve ser citado em qualquer trabalho derivado.
