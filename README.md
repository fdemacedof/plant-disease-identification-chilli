# plantpipe — Saúde e Fenologia de Plantas por Imagem

*[English version](README.en.md)*

Pipeline de treinamento para classificação de imagens de plantas em duas tarefas:

1. **Diagnóstico fitossanitário:** identificação de doenças e distúrbios foliares.
2. **Monitoramento fenológico:** estádios de desenvolvimento e condição dos frutos.

O pipeline recebe um dataset no formato "uma pasta por classe", padroniza as classes segundo um registro científico de rótulos, valida e divide os dados sem vazamento, treina um modelo (MobileNetV2 por padrão, via *transfer learning*), avalia no conjunto de teste e entrega um arquivo `.keras` acompanhado de um *model card* com tudo o que é necessário para integrá-lo a outros sistemas.

O primeiro caso de uso é a pimenteira (*Capsicum annuum*). Já há registros de rótulos e especificações para cabaça, abobrinha e mamoeiro; o pipeline é genérico para novas espécies.

```text
download → prepare-dataset → train → evaluate → predict
            (registro de     (estágios,  (teste, IC    (model card,
             rótulos, grupos, checkpoint,  por grupos,   integração)
             divisão)         MLflow)      relatórios)
```

## Estrutura do repositório

```text
├── src/plantpipe/          # Pacote Python (CLI: plantpipe)
├── configs/
│   ├── sources/            # Onde e como baixar cada dataset (URL, SHA-256, licença)
│   ├── datasets/           # Especificação de preparação de cada dataset
│   └── train/              # Configuração de treino de cada modelo
├── labels/                 # Registros de rótulos por espécie (ids, nomes pt-BR/en, metadados)
├── tests/                  # Testes automatizados (pytest)
├── train_models.ipynb      # Exemplo do pipeline completo em Python
├── data/                   # Dados brutos e preparados (ignorado pelo Git)
├── runs/                   # Execuções de treino: modelos e relatórios (ignorado pelo Git)
├── pyproject.toml / uv.lock
└── setup_env.sh
```

## Instalação

As dependências são gerenciadas com [uv](https://docs.astral.sh/uv/), que instala a versão correta do Python (3.12) e reproduz exatamente as versões registradas em `uv.lock`.

**Pré-requisitos:** [uv](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`), Git e, opcionalmente, uma GPU NVIDIA com driver recente — as bibliotecas CUDA são instaladas pelo próprio uv (apenas no Linux).

```bash
git clone https://github.com/seu-usuario/plant-disease-identification.git
cd plant-disease-identification
./setup_env.sh              # ambiente + ferramentas de desenvolvimento e notebook
./setup_env.sh --mlflow     # inclui o rastreamento de experimentos com MLflow
./setup_env.sh --kernel     # registra o kernel Jupyter "Python (plantpipe)"
```

O script verifica ao final se o TensorFlow detectou a GPU. **Windows:** `uv sync --all-groups`; o TensorFlow não oferece GPU nativa no Windows — use o WSL2 para treinar com GPU.

> O TensorFlow está fixado em 2.20: no pacote 2.21 a GPU não é detectada sem configurar `LD_LIBRARY_PATH` manualmente (falta o caminho da cuSOLVER no RPATH).

## Uso rápido

```bash
./setup_env.sh                                   # uma vez: ambiente + verificação da GPU
source .venv/bin/activate                        # opcional: dispensa o "uv run" abaixo

uv run plantpipe list                            # modelos disponíveis e últimos resultados
uv run plantpipe run capsicum_annuum_health      # dados → preparação → treino → avaliação
uv run plantpipe predict capsicum_annuum_health foto1.jpg foto2.jpg
```

`plantpipe run` baixa os dados se necessário, prepara o dataset só quando ele não existe ou mudou, treina e avalia no teste, mostrando barras de progresso com tempo restante. **Entre as etapas ele pergunta se deve continuar** (Enter = sim); responder `n` interrompe e mostra o comando para retomar.

| Opção | Efeito |
|---|---|
| `--quick` | Teste rápido do pipeline (1–2 épocas por estágio, ~1 min), salvo em `runs/_quick/` sem substituir o modelo principal |
| `-y`, `--yes` | Não pergunta entre as etapas (scripts); sem terminal interativo, também não pergunta |
| `--prepare` | Prepara o dataset de novo mesmo se estiver atualizado (ex.: imagens trocadas na pasta de origem) |
| `--track mlflow` | Registra também no MLflow |
| `--set chave=valor` | Sobrescreve a configuração (ex.: `--set training.batch_size=16`) |
| vários nomes | `plantpipe run capsicum_annuum_health capsicum_annuum_phenology` treina em sequência |

`evaluate` e `predict` aceitam o nome do modelo (usam o treino mais recente) ou a pasta de uma execução.

### Etapas individuais

```bash
uv run plantpipe download configs/sources/mendeley_chilli.yaml
uv run plantpipe prepare-dataset configs/datasets/capsicum_annuum_health.yaml
uv run plantpipe inspect data/prepared/capsicum_annuum_health
uv run plantpipe train configs/train/capsicum_annuum_health.yaml
uv run plantpipe evaluate capsicum_annuum_health [--dataset data/prepared/minhas_fotos]
```

* **Idioma:** mensagens em pt-BR por padrão; inglês com `--lang en`, `PLANTPIPE_LANG=en` ou `LANG=en_*`.
* **Progresso:** em terminais, barras com tempo restante estimado; em logs, uma linha por época (`PLANTPIPE_PROGRESS=0/1` força).
* **MLflow:** `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
* **Notebook:** `train_models.ipynb` executa o mesmo pipeline pela API Python.

## Como funciona

### Registro de rótulos (`labels/<espécie>.yaml`)

Cada classe tem um **id** curto em `snake_case` ASCII (usado nas pastas, no modelo e no model card), **nomes em pt-BR e inglês**, **aliases** (os nomes originais das pastas nos datasets) e metadados científicos opcionais. A estrutura segue referências usadas pela Embrapa e por bases internacionais:

| Campo | Referência |
|---|---|
| Espécie (`scientific_name`, `ids`) | Nome binomial; IDs [GBIF](https://www.gbif.org), [EPPO](https://gd.eppo.int), [AGROVOC](https://agrovoc.fao.org) e, para espécies nativas, [Flora e Funga do Brasil (REFLORA)](https://floradobrasil.jbrj.gov.br) |
| Estádio (`stage: {scale, code}`) | Escala **BBCH** por padrão; aceita escalas específicas da cultura (como a Embrapa faz para feijão e milho) |
| Agente causal (`agent`) | Nome científico do patógeno, quando o dataset o identifica (padrão do Agrofit/MAPA) |
| Conceito (`agrovoc`) | URI do AGROVOC/Agrotermos, com termos oficiais em pt-BR |
| Categoria (`category`) | `healthy`, `biotic`, `abiotic`, `stage` ou `condition` |

Os IDs foram verificados nas APIs do GBIF, EPPO e AGROVOC. A comparação entre pastas e aliases ignora maiúsculas, acentos e separadores (`White spot` = `White_Spot`); uma pasta sem correspondência interrompe a preparação, com sugestão do id mais parecido — sugestões nunca são aplicadas automaticamente.

### Preparação (`plantpipe prepare-dataset`)

1. **Validação:** cada imagem é decodificada por completo; arquivos corrompidos ou em formatos não suportados pelo TensorFlow são excluídos.
2. **Duplicatas e conflitos:** cópias exatas (SHA-256) na mesma classe são removidas; a mesma imagem — exata ou quase idêntica (dHash de 256 bits, distância ≤ 10) — em classes diferentes é **excluída como conflito de rótulo**.
3. **Grupos contra vazamento:** imagens que precisam ficar na mesma divisão são unidas em grupos:
   * **rajadas** — fotos do mesmo relógio (EXIF ou nome `AAAAMMDD_HHMMSS`) com até 3 s de intervalo;
   * **cópias quase idênticas** (dHash);
   * **grupos explícitos** por regex no caminho ou por CSV (ex.: câmera, planta, dia — essencial para séries temporais).
4. **Divisão** treino/validação/teste (70/15/15 por padrão) estratificada por classe sem separar grupos, com semente fixa.

A saída (`data/prepared/<nome>/`) contém `manifest.csv`, `excluded.csv` (com o motivo de cada exclusão) e `dataset.yaml`. As imagens não são copiadas.

> **Por que agrupar?** Na pimenteira, 64% das fotos consecutivas foram tiradas com menos de 1 s de intervalo — são a mesma folha. Uma divisão aleatória coloca quase-cópias no treino e no teste e infla as métricas. As 1.842 imagens de doenças formam apenas 477 grupos independentes.

### Treino (`plantpipe train`)

* Estágios configuráveis: cabeça com backbone congelado → *fine-tuning* a partir de uma camada (BatchNorm sempre congelado).
* Pesos de classe balanceados, semente global, *early stopping* e **checkpoint do melhor `val_loss` entre todos os estágios**.
* Precisão mista na GPU; o modelo final é exportado em float32.
* Backbones: `mobilenet_v2`, `mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_b0`.
* `preprocessing.crop_to_alpha`: em imagens com canal alfa (objeto recortado sobre fundo transparente), corta no retângulo do objeto antes de redimensionar; registrado no model card e aplicado por `evaluate` e `predict`.
* Saída em `runs/<nome>/<data-hora>/`: `config.yaml`, `environment.json` (versões, GPU, commit), `history.csv` (com tempo por época), `model.keras`, `model_card.json` e `eval/`.

### Avaliação (`plantpipe evaluate`)

Acurácia, acurácia balanceada, F1 macro/ponderado, top-2 e **intervalo de confiança de 95% por bootstrap de grupos** — imagens da mesma rajada não são tratadas como independentes. Gera matriz de confusão (CSV e PNG), métricas por classe, todas as predições e uma grade com os erros mais confiantes (útil para revisar rótulos).

### Integração (`model_card.json` e `Predictor`)

O model card define o contrato do modelo: entrada RGB 224×224 em float32 com valores 0–255 (normalização inclusa no modelo; redimensionamento bilinear sem preservar proporção; orientação EXIF não aplicada), saída softmax e a lista ordenada de classes com nomes bilíngues e metadados. Em Python:

```python
from plantpipe.predict import Predictor

clf = Predictor("runs/capsicum_annuum_health/20261214-135459")
for r in clf.predict(["foto.jpg"]):
    print(r["class_id"], r["name"]["pt_BR"], r["confidence"])
```

## Adicionando uma nova espécie

1. **Dados:** coloque as imagens em `data/raw/<fonte>/` no formato uma pasta por classe (subpastas aninhadas são aceitas). Para baixar automaticamente, crie `configs/sources/<fonte>.yaml` (veja o da pimenteira).
2. **Registro de rótulos:** copie `labels/capsicum_annuum.yaml` para `labels/<genero_especie>.yaml`. Preencha a espécie e as classes; liste em `aliases` os nomes exatos das pastas. Busque os IDs em [GBIF](https://api.gbif.org/v1/species/match?name=), [EPPO](https://gd.eppo.int) e [AGROVOC](https://agrovoc.fao.org); para espécies nativas, inclua o ID do REFLORA.
3. **Especificação:** copie `configs/datasets/capsicum_annuum_health.yaml`, ajuste `name`, `source`, `labels` e `task`. Para séries temporais (ex.: fotos a cada 10 min), defina `groups.regex` ou `groups.csv` agrupando por câmera/planta/dia.
4. **Prepare e revise:** `plantpipe prepare-dataset ...` e `plantpipe inspect ...`. Confira `excluded.csv` e os avisos (classes pequenas, grupos com rótulos mistos).
5. **Treine:** copie `configs/train/capsicum_annuum_health.yaml` para `configs/train/<nome>.yaml`, ajuste `name`, `dataset` e `dataset_spec`, e execute `plantpipe run <nome>`. Revise `eval/*/errors.png`.

## Resultados — pimenteira (*Capsicum annuum*)

Conjunto de **teste** (nunca visto no treino nem na seleção do modelo), com rajadas mantidas juntas. IC de 95% por bootstrap de grupos.

| Modelo | Classes | Acurácia | IC 95% | F1 macro | Acurácia balanceada | Top-2 | Grupos no teste |
|---|---|---|---|---|---|---|---|
| Saúde (`health`) | 6 | **93,9%** | 88,7%–97,9% | 0,929 | 93,9% | 98,9% | 69 |
| Fenologia (`phenology`) | 5 | **98,1%** | 95,6%–99,6% | 0,976 | 97,2% | 100% | 117 |

* **Comparação com o notebook original** (90% e 98%): aqueles números vinham de uma divisão aleatória com quase-cópias das mesmas folhas no treino e na validação, e não são diretamente comparáveis. Os novos são estimativas honestas — e a incerteza real (IC) é larga, porque o teste de doenças tem só 69 grupos independentes.
* **Ponto fraco do modelo de saúde:** 15% das imagens de `cercospora_leaf_spot` são classificadas como `bacterial_spot` — as mesmas duas classes que compartilhavam imagens idênticas no dataset original.
* **Fenologia:** o *fine-tuning* piorou a validação já na primeira época; o checkpoint manteve o modelo só com a cabeça treinada (época 9).
* **Sobreajuste:** acurácia de treino ~99% vs. 92–94% na validação; o aumento de dados e o dropout podem ser ajustados pela configuração.
* **Reprodutibilidade:** com a mesma semente, execuções repetidas reproduziram as mesmas métricas de teste.

### Outras espécies (dataset de cucurbitáceas e mamão)

Mesmo pipeline, com *fine-tuning* mais profundo (a partir da camada 50, taxa 1e-4) — a única variação que melhorou a validação nos experimentos com a cabaça (57% → 65%). Recortar a folha pelo canal alfa (`preprocessing.crop_to_alpha`) não ajudou nesse dataset, mas a opção fica disponível (desligada por padrão).

| Modelo | Classes | Acurácia (teste) | IC 95% | F1 macro | Top-2 | Treino |
|---|---|---|---|---|---|---|
| Cabaça (*Lagenaria siceraria*) | 8 | 58,9% | 50,3%–66,7% | 0,467 | 85,6% | 1 min 03 s |
| Mamoeiro (*Carica papaya*) | 6 | 68,3% | 55,6%–79,4% | 0,696 | 85,7% | 47 s |
| Abobrinha (*Cucurbita pepo*) — **só diagnóstico** | 8 | 78,8% | 67,2%–88,7% | 0,598 | 95,5% | 49 s |

**Esses modelos não estão prontos para uso.** A acurácia de *treino* fica abaixo de ~70% (na pimenteira passa de 95%): o modelo não consegue separar as classes nem nos dados que vê, o que aponta para rótulos pouco confiáveis — o mesmo dataset tem centenas de duplicatas e imagens em duas doenças ao mesmo tempo — e para classes visualmente muito próximas (ex.: `alternaria_leaf_blight` × `alternaria_leaf_blight_early` × `fungal_damage`). Várias classes têm apenas 2–6 imagens de teste, o que torna as métricas por classe pouco informativas. O caminho é curadoria dos rótulos (revisão por especialista, fusão de classes ambíguas) ou mais dados, não ajuste de hiperparâmetros.

### Qualidade dos dados

| Dataset | Imagens | Excluídas | Observações |
|---|---|---|---|
| Pimenteira — saúde | 1.856 | 14 | Imagens idênticas em `bacterial_spot` e `cercospora_leaf_spot`; 477 grupos de rajada |
| Pimenteira — fenologia | 1.714 | 0 | 790 grupos |
| Cabaça | 1.118 | 152 | 145 duplicatas exatas, 7 conflitos |
| Abobrinha | 626 | 195 | **133 imagens em duas classes ao mesmo tempo**; `Dry_Leaf` é inteiramente cópia de outras classes; `healthy` tem 6 imagens — não recomendado para treino sem curadoria |
| Mamoeiro | 438 | 30 | Duplicatas; `bacterial_blight` cai de 33 para 11 imagens |

O dataset de cucurbitáceas/mamão recomenda treinar nas imagens aumentadas; isso vazaria cópias para o teste — o pipeline usa só as originais e faz o aumento durante o treino. Nomes de arquivo com epoch em milissegundos nesse dataset são horários de exportação, não de captura, e por isso não são usados para agrupar.

### Desempenho (benchmark)

NVIDIA GeForce RTX 4050 Laptop (6 GB), CPU de 16 threads, TensorFlow 2.20, lote 32, imagens 224×224.

| Etapa | Tempo |
|---|---|
| `prepare-dataset` (saúde, 1.856 imagens / fenologia, 1.714 imagens) | 2 s / 2 s |
| `train` + avaliação — saúde (26 épocas, *early stopping*) | 1 min 39 s (treino: 1 min 32 s) |
| `train` + avaliação — fenologia (20 épocas, *early stopping*) | 1 min 20 s (treino: 1 min 12 s) |

| Tempo por época (saúde, mediana após a 1ª) | Cabeça | *Fine-tuning* |
|---|---|---|
| GPU (precisão mista) | 2,7 s | 2,7 s |
| CPU (`CUDA_VISIBLE_DEVICES=-1`) | 11,5 s | 12,0 s |

A GPU é cerca de **4,4× mais rápida** por época. A primeira época de cada estágio leva 10–15 s (decodificação e cache das imagens, compilação do grafo). O MobileNetV2 é pequeno, então a GPU fica subutilizada com lote 32; backbones maiores ou lotes maiores ampliam a vantagem. O notebook original levava 38–58 s por época na CPU, pois decodificava as imagens a cada época.

## Desenvolvimento

```bash
uv run pytest                 # testes (inclui treinos pequenos com dados sintéticos)
uv run pytest -m "not slow"   # só os rápidos
uv run ruff check src tests && uv run ruff format src tests
```

## Licenças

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

Os datasets **não são redistribuídos** neste repositório — o pipeline os obtém sob demanda. Ambos estão sob [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/), que permite uso, redistribuição e adaptação para qualquer fim, inclusive comercial, **desde que mantida a atribuição**.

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

Os modelos usam `MobileNetV2` com `weights: imagenet`. O arquivo de pesos distribuído pelo Keras está sob **Apache-2.0**, porém foi treinado sobre o ImageNet, cujos termos originais restringem o uso a **pesquisa não comercial**. Para fins acadêmicos não há impedimento; para uso comercial, esta é a dependência que exige análise jurídica prévia. O `model_card.json` de cada modelo registra essa ressalva.

### 4. Dependências Python

As dependências diretas são de licença permissiva: Apache-2.0 (TensorFlow, Keras, MLflow — opcional), BSD (NumPy, pandas, scikit-learn), MIT (PyYAML, gdown), MIT-CMU (Pillow) e PSF (Matplotlib). Uma varredura dos metadados dos 163 pacotes instalados (incluindo dependências transitivas, MLflow e ferramentas de desenvolvimento) **não encontrou nenhuma licença GPL, LGPL ou AGPL**, portanto não há efeito copyleft sobre o código deste projeto.

Três componentes são MPL-2.0 — `tqdm` (MPL-2.0 e MIT), `certifi` e a `libzmq` embutida no `pyzmq` (apenas no grupo `notebook`) —, copyleft fraco restrito aos arquivos do próprio componente, sem obrigação sobre código que apenas os importa. Na distribuição de imagens Docker ou binários empacotados, inclua os avisos de licença das dependências.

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

> **Nota sobre o download:** a base de pimenteira é obtida de um espelho no Google Drive por conveniência de banda (`configs/sources/mendeley_chilli.yaml`, com verificação de SHA-256). O conteúdo corresponde aos pacotes *Original Dataset* do DOI acima, que permanece a fonte canônica e deve ser citado em qualquer trabalho derivado.
