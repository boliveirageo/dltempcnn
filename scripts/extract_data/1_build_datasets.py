"""
Monta o CSV final de amostras (`conf["dados"]["samples_csv"]`) juntando TODOS
os CSVs de `conf["gee"]["samples_dir"]` que casarem com
`conf["gee"]["samples_pattern"]` - um arquivo por lote/grupo exportado pelo
extract_data_gee.py (hoje, um por `ano_ref`, ver esse script).

O QUE ESTE SCRIPT FAZ
----------------------
1. Encontra todos os CSVs do padrão configurado. Extrai do nome do arquivo o
   grupo (`anoNNNN`, se houver) e o número do lote (`loteNN`) e AVISA (não
   falha silenciosamente) se faltar algum número de lote dentro de um mesmo
   grupo - uma tarefa de exportação pode falhar ou ainda não ter terminado,
   e isso não deve passar despercebido.
2. Concatena os arquivos, descarta colunas que são só artefato do Earth
   Engine (`system:index`, `.geo` - a geometria real já está no
   shapefile/geopackage de origem) e usa `_point_id` como chave.
3. Confere se `_point_id` tem duplicatas entre arquivos (não deveria
   acontecer, mas se dois lotes se sobrepuserem por engano isso quebraria o
   join com o arquivo de pontos original).
4. Preenche lacunas de nuvem nas colunas com o prefixo
   `conf["dados"]["indice_prefixo"]` (ex.: `EVI2_01`..`EVI2_13`) por
   interpolação linear ao longo do tempo, linha a linha, e reporta quantas
   células/linhas não puderam ser preenchidas (linha sem nenhum valor
   válido).
5. Religa cada ponto às colunas de atributo do shapefile/geopackage original
   (`conf["dados"]["shapefile"]`) usando `_point_id` como a posição da linha
   nesse arquivo (mesma convenção usada em extract_data_gee.py:
   `gdf.reset_index(drop=True).index`) - mas só para atributos que ainda não
   vieram nos CSVs do GEE. Se o extract_data_gee.py já enviou todas as
   colunas (caso atual), este passo não altera nada.
6. Salva o resultado final em `conf["dados"]["samples_csv"]`.
"""
import argparse
import glob
import os
import re
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml

_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "settings.yaml"
with open(_CONFIG_PATH, "r", encoding="utf-8") as _f:
    conf = yaml.safe_load(_f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Junta os CSVs de lotes exportados pelo extract_data_gee.py em um único dataset."
    )
    parser.add_argument(
        "-d", "--pasta", dest="samples_dir", default=None,
        help=f"Pasta com os CSVs a juntar. Se omitido, usa settings.yaml (gee.samples_dir): '{conf['gee']['samples_dir']}'.",
    )
    parser.add_argument(
        "-p", "--padrao", dest="samples_pattern", default=None,
        help=f"Padrão glob dos arquivos dentro da pasta. Se omitido, usa settings.yaml (gee.samples_pattern): '{conf['gee']['samples_pattern']}'.",
    )
    parser.add_argument(
        "-s", "--shapefile", dest="shapefile", default=None,
        help=f"Shapefile/geopackage original para religar atributos. Se omitido, usa settings.yaml (dados.shapefile): '{conf['dados']['shapefile']}'.",
    )
    parser.add_argument(
        "-o", "--saida", dest="samples_csv", default=None,
        help=f"Caminho do CSV final. Se omitido, usa settings.yaml (dados.samples_csv): '{conf['dados']['samples_csv']}'.",
    )
    return parser.parse_args()

COLUNAS_DESCARTAR_GEE = ["system:index", ".geo"]


def listar_arquivos(pasta, padrao):
    caminhos = sorted(glob.glob(os.path.join(pasta, padrao)))
    if not caminhos:
        raise FileNotFoundError(
            f"Nenhum arquivo encontrado em '{pasta}' com o padrão '{padrao}'."
        )

    arquivos = []
    for caminho in caminhos:
        nome = os.path.basename(caminho)
        m_grupo = re.search(r"ano(\d+(?:_\d+)?)", nome)
        m_lote = re.search(r"lote(\d+)", nome)
        grupo = m_grupo.group(1) if m_grupo else "unico"
        lote = int(m_lote.group(1)) if m_lote else 1
        arquivos.append((grupo, lote, caminho))

    arquivos.sort(key=lambda x: (x[0], x[1]))
    return arquivos


def checar_sequencia(arquivos):
    lotes_por_grupo = defaultdict(list)
    for grupo, lote, _ in arquivos:
        lotes_por_grupo[grupo].append(lote)

    for grupo, lotes in sorted(lotes_por_grupo.items()):
        esperado = set(range(min(lotes), max(lotes) + 1))
        faltando = sorted(esperado - set(lotes))
        if faltando:
            print(
                f"[ALERTA] grupo '{grupo}': lote(s) ausente(s) {faltando}. "
                "A(s) tarefa(s) de exportação correspondente(s) pode(m) ter "
                "falhado, ainda estar(em) rodando no GEE, ou o CSV não foi "
                "baixado do Drive. O dataset final vai sair incompleto até "
                "isso ser resolvido."
            )


def carregar_e_concatenar(arquivos):
    partes = []
    for grupo, lote, caminho in arquivos:
        df = pd.read_csv(caminho)
        df["_grupo"] = grupo
        df["_lote"] = lote
        partes.append(df)
        print(f"  grupo {grupo}, lote {lote:02d}: {len(df)} pontos ({os.path.basename(caminho)})")

    df_total = pd.concat(partes, ignore_index=True)

    duplicados = df_total["_point_id"].duplicated().sum()
    if duplicados:
        print(
            f"[ALERTA] {duplicados} valor(es) de _point_id duplicado(s) entre "
            "arquivos - verifique se algum lote foi exportado mais de uma vez."
        )

    colunas_manter = [c for c in df_total.columns if c not in COLUNAS_DESCARTAR_GEE]
    return df_total[colunas_manter].sort_values("_point_id").reset_index(drop=True)


def preencher_lacunas_nuvem(df, prefixo):
    colunas_indice = sorted(c for c in df.columns if c.startswith(prefixo))
    if not colunas_indice:
        print(f"[ALERTA] nenhuma coluna com prefixo '{prefixo}' encontrada - nada para interpolar.")
        return df

    n_nan_antes = df[colunas_indice].isna().sum().sum()
    linhas_sem_nenhum_valor = df[colunas_indice].isna().all(axis=1).sum()

    df[colunas_indice] = df[colunas_indice].interpolate(
        method="linear", axis=1, limit_direction="both"
    )

    n_nan_depois = df[colunas_indice].isna().sum().sum()

    print(f"\nValores '{prefixo}*' vazios antes da interpolação: {n_nan_antes}")
    print(f"Valores '{prefixo}*' vazios depois da interpolação: {n_nan_depois}")
    print(f"Linhas sem NENHUM valor válido (não foi possível preencher): {linhas_sem_nenhum_valor}")

    return df


def religar_atributos_originais(df, shapefile_path):
    gdf = gpd.read_file(shapefile_path)
    gdf = gdf.reset_index(drop=True)
    gdf["_point_id"] = gdf.index

    # Mesma normalização de nome de coluna usada em extract_data_gee.py antes
    # de enviar ao GEE (Earth Engine rejeita "." em nome de propriedade) -
    # sem isso, colunas como 'geometry_bbox.xmin' pareceriam "ausentes" aqui
    # mesmo já estando nos CSVs do GEE como 'geometry_bbox_xmin', duplicando.
    gdf = gdf.rename(columns={c: c.replace(".", "_") for c in gdf.columns if "." in c})

    colunas_atributo = [
        c for c in gdf.columns
        if c not in ("geometry", "_point_id") and c not in df.columns
    ]

    if not colunas_atributo:
        print("Nenhuma coluna de atributo faltante - os CSVs do GEE já trazem todos os atributos originais.")
        return df

    print(f"Trazendo do arquivo original as colunas ausentes: {colunas_atributo}")
    n_antes = len(df)
    df = df.merge(gdf[["_point_id"] + colunas_atributo], on="_point_id", how="left")
    if len(df) != n_antes:
        print(f"[ALERTA] número de linhas mudou no merge com o arquivo original: {n_antes} -> {len(df)}")

    return df


if __name__ == "__main__":
    args = parse_args()

    samples_dir = args.samples_dir or conf["gee"]["samples_dir"]
    samples_pattern = args.samples_pattern or conf["gee"]["samples_pattern"]
    shapefile = args.shapefile or conf["dados"]["shapefile"]
    samples_csv = args.samples_csv or conf["dados"]["samples_csv"]
    indice_prefixo = conf["dados"]["indice_prefixo"]

    print(f"Procurando arquivos em: {samples_dir} (padrão: '{samples_pattern}')")
    arquivos = listar_arquivos(samples_dir, samples_pattern)
    print(f"{len(arquivos)} arquivo(s) encontrado(s).")

    checar_sequencia(arquivos)

    print("\nCarregando e concatenando arquivos...")
    df = carregar_e_concatenar(arquivos)
    print(f"\nTotal de pontos concatenados: {len(df)}")

    df = preencher_lacunas_nuvem(df, indice_prefixo)

    print(f"\nReligando atributos originais de: {shapefile}")
    df = religar_atributos_originais(df, shapefile)

    df.to_csv(samples_csv, index=False)
    print(f"\nDataset final salvo em: {samples_csv}")
    print(f"Shape final: {df.shape}")
