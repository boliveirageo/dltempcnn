# DLTempCNN

Pipeline em Python para mapear **Integração Lavoura-Pecuária (ILP)** a partir de séries mensais de **EVI2** do Sentinel-2. O fluxo extrai dados no Google Earth Engine, consolida amostras, pré-treina um encoder TempCNN por reconstrução da série, ajusta o classificador com amostras rotuladas e classifica pixels de um GeoTIFF multibanda.

## Estrutura

| Arquivo ou pasta | Função |
| --- | --- |
| [`scripts/extract_data/0_extract_data_gee.py`](scripts/extract_data/0_extract_data_gee.py) | Extrai medianas mensais de EVI2 de geometrias de um Shapefile ou GeoPackage. Usa Sentinel-2 Harmonized e Cloud Score Plus e exporta os resultados em lotes CSV para o Google Drive. |
| [`scripts/extract_data/1_build_datasets.py`](scripts/extract_data/1_build_datasets.py) | Junta os lotes, interpola lacunas na série de EVI2 e recupera os atributos originais que estiverem ausentes usando `_point_id`. |
| [`scripts/train_model/0_self_supervised_learning_ssl.py`](scripts/train_model/0_self_supervised_learning_ssl.py) | Ajusta um `StandardScaler` por posição mensal e pré-treina um autoencoder temporal. Salva o autoencoder, os pesos do encoder e o normalizador. |
| [`scripts/train_model/1_finetunning_model.py`](scripts/train_model/1_finetunning_model.py) | Reutiliza a arquitetura, os pesos do encoder e o normalizador do pré-treino para ajustar o classificador de quatro classes. Exibe métricas de classificação e a matriz de confusão. |
| [`scripts/predict/classification.py`](scripts/predict/classification.py) | Aplica o classificador e o normalizador a um GeoTIFF de EVI2 mensal e gera mapas de classes e confiança. |
| `models/` | Pasta reservada aos artefatos de treinamento. Está vazia na estrutura documentada. |

## Dependências

O arquivo [requirements.txt](requirements.txt) lista as dependências dos scripts. Com o ambiente Python ativo, execute o comando abaixo na raiz do repositório.

```bash
python -m pip install -r requirements.txt
```

## Preparação e treinamento

1. **Extração.** Disponibilize `scripts/extract_data/config/settings.yaml` e o módulo `utils.functions` no caminho de importação do Python. Ambos são dependências externas à estrutura atual. O YAML define o projeto, a URL e o tamanho dos lotes no grupo `gee`, além do número de meses, do CRS de saída e da janela padrão no grupo `dados`. É necessário ter acesso ao projeto do Earth Engine usado na extração.

   ```bash
   python scripts/extract_data/0_extract_data_gee.py --arquivo dados/amostras.gpkg --coluna-ano ano_ref
   ```

   A coluna de ano é opcional. Na ausência da opção, o script procura `ano_ref` ou `cropYear` e usa a janela do YAML quando essas colunas estiverem ausentes. As colunas `EVI2_01`, `EVI2_02` e seguintes representam posições relativas na janela temporal.

2. **Consolidação.** Baixe os CSVs exportados para uma pasta local e use o mesmo arquivo geográfico da extração para recuperar os atributos. O script também lê `dados.indice_prefixo` do YAML.

   ```bash
   python scripts/extract_data/1_build_datasets.py --pasta dados/lotes --padrao "*.csv" --shapefile dados/amostras.gpkg --saida dados/amostras_evi2.csv
   ```

3. **Pré-treino e ajuste fino.** Ajuste `DADOS_SSL`, `DADOS_FINETUNE` e `PASTA_SAIDA` nos scripts, que ainda usam caminhos absolutos da máquina de origem. O ajuste fino espera um CSV com colunas `EVI2_*` em ordem cronológica relativa e o rótulo numérico `classe`. O import dinâmico em `1_finetunning_model.py` aponta para `train_model_tempcnn_ssl_agri_pasto_ilp.py`. Na estrutura atual, a implementação correspondente está em `0_self_supervised_learning_ssl.py`. Atualize esse caminho antes de rodar o ajuste fino.

   ```bash
   python scripts/train_model/0_self_supervised_learning_ssl.py
   python scripts/train_model/1_finetunning_model.py
   ```

   O pré-treino gera `autoencoder_ssl.keras`, `encoder_ssl.weights.h5` e `scaler_evi2.pkl`. O ajuste fino usa os pesos e o mesmo normalizador para gerar `melhor_modelo_agri_pasto_ilp_ft.keras`.

## Inferência em imagem

Use um GeoTIFF multibanda com uma banda de EVI2 por mês, na mesma ordem e com a mesma quantidade de meses do treinamento. Forneça o modelo ajustado e o normalizador do mesmo treino.

```bash
python scripts/predict/classification.py -i dados/evi2_mensal.tif -o resultados --model models/melhor_modelo_agri_pasto_ilp_ft.keras --scaler models/scaler_evi2.pkl --interpolar
```

Por padrão, bandas inteiras são divididas por `10000`. Use `--escala` se a fonte adotar outro fator. Bandas em ponto flutuante mantêm a escala original. `--interpolar` preenche lacunas temporais quando o pixel tem observações válidas.

| Saída | Conteúdo |
| --- | --- |
| `classificacao_agri_pasto_ilp_<imagem>.tif` | Classe com maior probabilidade por pixel. |
| `confianca_agri_pasto_ilp_<imagem>.tif` | Probabilidade máxima do classificador por pixel, correspondente à classe escolhida. |

Os códigos do mapa são **1** para Agricultura, **2** para Pastagem, **3** para ILP, **4** para Outras e **255** para sem dados.
