import argparse
import time
from pathlib import Path

import ee
import geemap
import pandas as pd
import geopandas as gpd
import yaml
from utils.functions import *


_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "settings.yaml"
with open(_CONFIG_PATH, "r", encoding="utf-8") as _f:
    conf = yaml.safe_load(_f)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extrai EVI2 mensal via Google Earth Engine para os "
            "pontos de um shapefile/geopackage."
        )
    )
    parser.add_argument(
        "-f", "--arquivo",
        dest="shapefile",
        required=True,
        help=(
            "Caminho do shapefile/geopackage de pontos a extrair (.shp, .gpkg). "
            "Obrigatório - o caminho padrão em config/settings.yaml "
            "(dados.shapefile) está desatualizado, então não é mais usado como "
            "fallback automático."
        ),
    )
    parser.add_argument(
        "--coluna-ano", dest="coluna_ano", default=None,
        help=(
            "Nome da coluna do shapefile/geopackage que define a janela temporal "
            "de cada ponto (cada valor distinto vira um grupo, com sua própria "
            "janela de `meses` meses terminando em 31/out). Aceita dois formatos "
            "de valor na coluna: um ano único (ex.: 2023 -> janela 01/10/2022 a "
            "31/10/2023) ou um intervalo 'AAAA/AAAA' (ex.: '2018/2019' -> janela "
            "01/10/2018 a 31/10/2019). Se omitido, tenta detectar automaticamente "
            "'ano_ref' ou 'cropYear' no arquivo (comportamento antigo); se nenhuma "
            "das duas existir, usa a janela única de settings.yaml."
        ),
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    PROJETO_GEE = conf["gee"]["project"]
    SHAPEFILE = args.shapefile

    if not Path(SHAPEFILE).exists():
        raise FileNotFoundError(
            f"Arquivo de pontos não encontrado: '{SHAPEFILE}'. Confira o "
            "caminho passado em --arquivo ou em config/settings.yaml "
            "(dados.shapefile)."
        )
    print(f"Arquivo de pontos a extrair: {SHAPEFILE}")

    # Autenticação no GEE
    ee.Authenticate(force=True)
    project = PROJETO_GEE  # Alterar para o seu projeto do GEE

    # Inicialização do GEE
    ee.Initialize(project=project, opt_url=conf["gee"]["url"])

    print("Google Earth Engine inicializado com sucesso!")
    print("Convertendo os dados para GEE")

    gdf_pontos = gpd.read_file(SHAPEFILE)
    gdf_pontos = gdf_pontos.reset_index(drop=True)
    gdf_pontos["_point_id"] = gdf_pontos.index

    # O Earth Engine rejeita nome de propriedade de Feature com "." (erro
    # "Invalid property name"); normaliza antes de converter os pontos pro GEE.
    colunas_renomeadas = {c: c.replace(".", "_") for c in gdf_pontos.columns if "." in c}
    if colunas_renomeadas:
        gdf_pontos = gdf_pontos.rename(columns=colunas_renomeadas)
        print(f"Colunas renomeadas por terem '.' no nome (GEE não aceita): {colunas_renomeadas}")

    n_pontos = len(gdf_pontos)
    batch_size = conf["gee"]["batch_size"]
    numero_meses = conf["dados"]["meses"]
    nome_arquivo_base = conf["gee"]["base_name"]
    print(f"Colunas enviadas ao GEE: {list(gdf_pontos.columns)}")

    # Estimativa de payload: tamanho do GeoJSON puro de um lote x fator de
    # inflação empírico da codificação do GEE (~14x, medido comparando um
    # payload que estourou o limite de 10 MB com o GeoJSON puro equivalente).
    # É uma estimativa, não uma garantia - mas já evita rodar lotes fadados
    # a falhar.
    FATOR_INFLACAO_GEE = 14
    LIMITE_GEE_BYTES = 10 * 1024 * 1024

    # =========================================================================
    # Agrupamento por janela temporal: cada grupo de pontos usa sua própria
    # janela de `meses` meses terminando em 31/out do ano final e começando
    # em 01/out do ano anterior. A coluna que define essa janela é escolhida
    # assim, em ordem de prioridade:
    #   1. --coluna-ano, se o usuário informou explicitamente.
    #   2. Detecção automática: 'ano_ref' ou 'cropYear' no arquivo (nomes de
    #      coluna já usados em lotes anteriores - mantém compatibilidade com
    #      o comportamento antigo, fixo nesses dois nomes).
    #   3. Nenhuma das duas -> usa a janela única de config/settings.yaml.
    #
    # Em qualquer coluna (seja via --coluna-ano ou autodetectada), cada valor
    # distinto é interpretado em um de dois formatos:
    #   - um ano único (ex.: 2023 -> janela 01/10/2022 a 31/10/2023)
    #   - um intervalo "AAAA/AAAA" (ex.: "2018/2019" -> 01/10/2018 a 31/10/2019)
    # =========================================================================
    coluna_ano = args.coluna_ano
    if coluna_ano is None:
        if "ano_ref" in gdf_pontos.columns:
            coluna_ano = "ano_ref"
        elif "cropYear" in gdf_pontos.columns:
            coluna_ano = "cropYear"

    if coluna_ano is not None:
        if coluna_ano not in gdf_pontos.columns:
            raise ValueError(
                f"Coluna '{coluna_ano}' (--coluna-ano) não encontrada no arquivo. "
                f"Colunas disponíveis: {list(gdf_pontos.columns)}"
            )
        print(f"Coluna usada para definir a janela temporal: '{coluna_ano}'")
        grupos = []
        for valor, grupo_gdf in gdf_pontos.groupby(coluna_ano):
            valor_str = str(valor)
            if "/" in valor_str:
                # Formato intervalo "AAAA/AAAA" (estilo cropYear).
                ano_inicio_str, ano_fim_str = valor_str.split("/")
                rotulo_grupo = valor_str.replace("/", "_")
            else:
                # Formato ano único (estilo ano_ref). int(float(...)) tolera
                # tanto "2023" (string/int) quanto "2023.0" (coluna lida como
                # float pelo GeoPandas).
                ano_fim = int(float(valor_str))
                ano_inicio_str, ano_fim_str = str(ano_fim - 1), str(ano_fim)
                rotulo_grupo = ano_fim_str
            grupos.append((
                rotulo_grupo,
                grupo_gdf.reset_index(drop=True),
                f"{ano_inicio_str}-10-01",
                f"{ano_fim_str}-10-31",
            ))
    else:
        grupos = [("unico", gdf_pontos, conf["dados"]["data_inicial"], conf["dados"]["data_final"])]

    # Pula grupos cuja janela não tem NENHUMA chance de ter imagem Sentinel-2:
    # totalmente antes do lançamento do S2A (2015-06-23) ou totalmente no
    # futuro (depois de hoje). Evita gastar tarefa de exportação do GEE em
    # lotes que vão sair 100% vazios.
    SENTINEL2_LANCAMENTO = pd.Timestamp("2015-06-23")
    hoje = pd.Timestamp.now().normalize()
    grupos_validos, grupos_pulados = [], []
    for rotulo_grupo, grupo_gdf, data_inicial_str, data_final_str in grupos:
        if pd.Timestamp(data_final_str) < SENTINEL2_LANCAMENTO or pd.Timestamp(data_inicial_str) > hoje:
            grupos_pulados.append((rotulo_grupo, len(grupo_gdf), data_inicial_str, data_final_str))
        else:
            grupos_validos.append((rotulo_grupo, grupo_gdf, data_inicial_str, data_final_str))

    if grupos_pulados:
        print("\n[INFO] grupo(s) pulado(s) por não ter nenhuma imagem Sentinel-2 possível na janela:")
        for rotulo_grupo, n_grupo_pulado, data_inicial_str, data_final_str in grupos_pulados:
            print(f"  - grupo '{rotulo_grupo}': {n_grupo_pulado} pontos, janela {data_inicial_str} a {data_final_str}")

    grupos = grupos_validos

    print(f"{n_pontos} pontos no total, {len(grupos)} grupo(s) temporal(is) a processar.")

    tarefas = []

    for rotulo_grupo, grupo_gdf, data_inicial_str, data_final_str in grupos:
        n_grupo = len(grupo_gdf)
        n_lotes = -(-n_grupo // batch_size)  # divisão com arredondamento para cima

        print(
            f"\n### Grupo '{rotulo_grupo}': {n_grupo} pontos, janela {data_inicial_str} a "
            f"{data_final_str}, processando em {n_lotes} lote(s) de até {batch_size} pontos. ###"
        )

        # Datas de início e fim do grupo
        data_inicio = ee.Date(data_inicial_str)
        data_fim = ee.Date(data_final_str)

        # Meses completos a partir de data_inicio -> colunas mensais
        meses_list = ee.List.sequence(0, numero_meses - 1)

        data_inicio_pd = pd.Timestamp(data_inicial_str)
        mapa_colunas = ", ".join(
            f"EVI2_{n + 1:02d}={(data_inicio_pd + pd.DateOffset(months=n)).strftime('%Y-%m')}"
            for n in range(numero_meses)
        )
        print(f"Correspondência coluna -> mês calendário neste grupo: {mapa_colunas}")

        for i in range(n_lotes):
            inicio_lote = i * batch_size
            fim_lote = inicio_lote + batch_size
            lote_gdf = grupo_gdf.iloc[inicio_lote:fim_lote]

            amostra_lote = lote_gdf.copy()
            for col in amostra_lote.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
                amostra_lote[col] = amostra_lote[col].astype(str)
            tamanho_geojson = len(amostra_lote.to_json().encode("utf-8"))
            tamanho_estimado_gee = tamanho_geojson * FATOR_INFLACAO_GEE
            if tamanho_estimado_gee > LIMITE_GEE_BYTES:
                print(
                    f"[ALERTA] payload estimado do lote (~{tamanho_estimado_gee / 1024 / 1024:.1f} MB) "
                    f"pode passar do limite de 10 MB do GEE. Considere reduzir "
                    f"`batch_size` em config/settings.yaml (hoje: {batch_size})."
                )
            else:
                print(f"Payload estimado do lote: ~{tamanho_estimado_gee / 1024 / 1024:.1f} MB (limite: 10 MB) - OK.")

            print(
                f"\n--- Grupo {rotulo_grupo}, lote {i + 1}/{n_lotes}: pontos {inicio_lote} a "
                f"{min(fim_lote, n_grupo) - 1} ---"
            )
            pontos_ee = geemap.geopandas_to_ee(lote_gdf)

            # =====================================================================
            # 4. COLEÇÃO SENTINEL 2 E CÁLCULO MENSAL DO EVI2 (por lote)
            # =====================================================================
            print("Acessando imagens Sentinel")
            colecao_s2 = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterDate(
                data_inicio, data_fim
            ).filterBounds(pontos_ee)

            # 2. Coleção do Cloud Score Plus
            cs_plus = ee.ImageCollection(
                "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
            ).filterDate(data_inicio, data_fim).filterBounds(pontos_ee)

            # 3. Une as duas coleções e aplica máscara e cálculo do EVI2
            colecao_s2 = (
                colecao_s2.linkCollection(cs_plus, ["cs"])
                .map(aplicar_mascara_cloud_score)
                .map(calcular_evi2)
            )

            # Cria a imagem multibanda contendo as bandas de EVI2 mensal
            print("Calculando o EVI2 Mediano mensal das imagens do Sentinel 2")
            bandas_mensais_evi2 = ee.ImageCollection(
                meses_list.map(lambda n: extrair_mediana_mes(n, data_inicio, colecao_s2))
            ).toBands()

            # Renomeia as bandas pela posição relativa dentro da janela (EVI2_01..EVI2_13),
            # e não pelo ano/mês calendário: a janela de cada grupo começa em um ano
            # calendário diferente, então um nome calendário (ex.: EVI2_2022_10) geraria
            # colunas diferentes por grupo e, ao concatenar os CSVs, cada EVI2 cairia numa
            # coluna nova em vez de se somar à série já existente. A ordem das bandas em
            # `bandas_mensais_evi2` segue a ordem de `meses_list` (0..numero_meses-1), então
            # renomear pela mesma sequência mantém o pareamento banda <-> mês relativo.
            nomes_relativos = meses_list.map(
                lambda n: ee.String("EVI2_").cat(ee.Number(n).add(1).format("%02d"))
            )
            bandas_mensais_evi2 = bandas_mensais_evi2.rename(nomes_relativos)

            print("Extraindo os valores dos pontos via Google Earth Engine...")
            dados_extraidos = bandas_mensais_evi2.reduceRegions(
                collection=pontos_ee,
                # median() agrega todos os pixels de 10m dentro de cada geometria. Para
                # ponto costuma haver só 1 pixel (mesmo resultado de first()); para
                # polígono (talhão) agrega a área toda em vez de pegar 1 pixel arbitrário.
                reducer=ee.Reducer.median(),
                scale=10,  # Resolução de 10m do Sentinel-2
                crs=conf["dados"]["crs_saida"],
            )

            # =====================================================================
            # 5. EXPORTAÇÃO EM LOTE PARA O GOOGLE DRIVE (EVITA TIMEOUT)
            # =====================================================================
            nome_tarefa = f"sentinel2_evi2_mensal_export_ano{rotulo_grupo}_lote{i + 1:02d}"
            nome_arquivo_csv = f"{nome_arquivo_base}_ano{rotulo_grupo}_lote{i + 1:02d}"

            task = ee.batch.Export.table.toDrive(
                collection=dados_extraidos,
                description=nome_tarefa,
                fileNamePrefix=nome_arquivo_csv,
                folder='GEE_Exportacoes',
                fileFormat="CSV",
            )

            # Inicia o processamento no servidor do GEE
            task.start()
            print(f"Tarefa '{nome_tarefa}' enviada ao Earth Engine com sucesso! Processando em segundo plano...")
            tarefas.append((nome_tarefa, nome_arquivo_csv, task))

    # =========================================================================
    # 6. MONITORAMENTO DE TODAS AS TAREFAS
    # =========================================================================
    print(f"\n{len(tarefas)} tarefa(s) de exportação enviada(s). Acompanhando o status de cada uma...")
    for nome_tarefa, nome_arquivo_csv, task in tarefas:
        while task.active():
            print(f"[{nome_tarefa}] Aguardando conclusão do processamento no servidor GEE...")
            time.sleep(15)  # Checa o status a cada 15 segundos

        status = task.status()
        if status["state"] == "COMPLETED":
            print(f"[{nome_tarefa}] Sucesso! '{nome_arquivo_csv}.csv' disponível na pasta 'GEE_Exportacoes' do Drive.")
        else:
            print(f"[{nome_tarefa}] Erro: {status.get('error_message', 'Verifique a aba Tasks no GEE')}")

    print(
        "\nTodos os lotes foram processados. Baixe os CSVs da pasta 'GEE_Exportacoes' do Drive e "
        "concatene-os (ex.: pandas.concat) usando a coluna '_point_id' para religar cada linha à "
        f"posição correspondente no arquivo original ('{SHAPEFILE}')."
    )