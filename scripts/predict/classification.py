"""
Classifica um GeoTIFF de EVI2 mensal (n bandas) em 4 classes
(1 = Agricultura, 2 = Pastagem, 3 = ILP, 4 = Outras), usando o TempCNN
(SSL + fine-tuning) treinado em train_finetunning_model_agri_pasto_ilp.py.

- softmax de 4 saídas (argmax -> índice 0..3 -> valores de classe 1..4);
- aplica o MESMO StandardScaler (por mês) usado no treino (scaler_evi2.pkl).
"""
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import joblib
import numpy as np
import rasterio
import tensorflow as tf

NODATA_CLASSE = 255
CLASSE_VALORES = [1, 2, 3, 4]
NOMES_CLASSE = {1: "Agricultura", 2: "Pastagem", 3: "ILP", 4: "Outras"}
CORES = {
    1: (230, 190, 60, 255),
    2: (140, 200, 90, 255),
    3: (235, 104, 52, 255),
    4: (140, 140, 140, 255),
    NODATA_CLASSE: (0, 0, 0, 0),
}

PASTA_MODELO = Path(r"C:\Users\Bernard\Documents\Projetos\ILPF\models\ssl_model\agri_pasto_ilp")
MODEL_PATH_PADRAO = PASTA_MODELO / "melhor_modelo_agri_pasto_ilp_ft.keras"
SCALER_PATH_PADRAO = PASTA_MODELO / "scaler_evi2.pkl"


def parse_args():
    p = argparse.ArgumentParser(description="Classifica GeoTIFF de EVI2 mensal em Agricultura/Pastagem/ILP/Outras.")
    p.add_argument("-i", "--imagem", required=True)
    p.add_argument("-o", "--saida", required=True)
    p.add_argument("--model", default=str(MODEL_PATH_PADRAO))
    p.add_argument("--scaler", default=str(SCALER_PATH_PADRAO))
    p.add_argument("--batch-size", type=int, default=65536)
    p.add_argument("--escala", type=float, default=10000.0,
                   help="Fator de escala de imagens INTEIRAS (EVI2 = valor / escala). Ignorado se a imagem for float.")
    p.add_argument("--interpolar", action="store_true",
                   help="Interpola linearmente no tempo meses sem dado (NaN) antes de classificar.")
    return p.parse_args()


def interpolar_temporal(arr):
    """Interpolação linear ao longo das bandas, pixel a pixel."""
    T, H, W = arr.shape
    data = arr.reshape(T, H * W).astype("float32")
    valido = ~np.isnan(data)
    tem_algum_valido = valido.any(axis=0)

    indices = np.arange(T, dtype="float32")[:, None]
    idx_anterior = np.maximum.accumulate(np.where(valido, np.arange(T)[:, None], -1), axis=0)
    idx_seguinte = np.minimum.accumulate(np.where(valido, np.arange(T)[:, None], T)[::-1], axis=0)[::-1]

    valor_anterior = np.take_along_axis(data, np.clip(idx_anterior, 0, T - 1), axis=0)
    valor_seguinte = np.take_along_axis(data, np.clip(idx_seguinte, 0, T - 1), axis=0)

    intervalo = (idx_seguinte - idx_anterior).astype("float32")
    intervalo[intervalo == 0] = 1.0
    interpolado = valor_anterior + (indices - idx_anterior) / intervalo * (valor_seguinte - valor_anterior)
    interpolado = np.where(idx_anterior < 0, valor_seguinte, interpolado)
    interpolado = np.where(idx_seguinte >= T, valor_anterior, interpolado)

    resultado = np.where(valido, data, interpolado)
    resultado = np.where(tem_algum_valido[None, :], resultado, np.nan)
    return resultado.reshape(T, H, W)


if __name__ == "__main__":
    args = parse_args()
    if not Path(args.imagem).exists():
        raise FileNotFoundError(f"Imagem não encontrada: '{args.imagem}'.")

    print("📂 Carregando o modelo e o scaler...")
    model = tf.keras.models.load_model(args.model)
    scaler = joblib.load(args.scaler)

    print(f"📖 Lendo o GeoTIFF: {args.imagem}")
    with rasterio.open(args.imagem) as src:
        arr = src.read().astype("float32")
        profile = src.profile.copy()
        eh_inteiro = np.issubdtype(np.dtype(src.dtypes[0]), np.integer)
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[arr == src.nodata] = np.nan          # 1º: nodata -> NaN (antes de dividir)
    if eh_inteiro:
        arr /= args.escala                           # 2º: inteiro -> float na escala do treino (NaN continua NaN)
        print(f"Imagem inteira detectada: convertida para float dividindo por {args.escala:g}")

    # Salvaguarda: EVI2 válido fica em torno de -0.3 a 1.1. Acima de 2 = escala errada (ex.: imagem x10000 sem conversão).
    vmax = float(np.nanmax(arr)) if np.isfinite(arr).any() else 0.0
    if vmax > 2:
        raise ValueError(f"EVI2 máximo = {vmax:.1f}: a imagem parece estar multiplicada por uma escala e não foi convertida. Use --escala.")

    n_bands, H, W = arr.shape
    colsNum = model.input_shape[1]
    if n_bands != colsNum:
        raise ValueError(f"A imagem tem {n_bands} banda(s), mas o modelo espera {colsNum} meses.")

    if args.interpolar:
        arr = interpolar_temporal(arr)

    flat = arr.transpose(1, 2, 0).reshape(H * W, n_bands)
    mask_nan = np.isnan(flat).any(axis=1)
    print(f"Pixels: {H * W:,} total, {mask_nan.sum():,} sem dado ({mask_nan.mean():.1%}), {(~mask_nan).sum():,} a classificar")

    validos = flat[~mask_nan]
    X = scaler.transform(validos).reshape(-1, n_bands, 1).astype("float32")

    print("🧠 Executando a inferência...")
    proba = model.predict(X, batch_size=args.batch_size, verbose=1)
    idx = np.argmax(proba, axis=1)
    pred_valores = np.array(CLASSE_VALORES, dtype="uint8")[idx]

    mapa = np.full(H * W, NODATA_CLASSE, dtype="uint8")
    mapa[~mask_nan] = pred_valores
    mapa = mapa.reshape(H, W)

    conf = np.full(H * W, np.nan, dtype="float32")
    conf[~mask_nan] = proba.max(axis=1)
    conf = conf.reshape(H, W)

    out_dir = Path(args.saida)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.imagem).stem

    caminho_classes = out_dir / f"classificacao_agri_pasto_ilp_{stem}.tif"
    p_cls = profile.copy()
    p_cls.update(count=1, dtype="uint8", nodata=NODATA_CLASSE)
    with rasterio.open(caminho_classes, "w", **p_cls) as dst:
        dst.write(mapa, 1)
        dst.write_colormap(1, CORES)
        dst.update_tags(1, **{f"classe_{k}": v for k, v in NOMES_CLASSE.items()})
    print(f"✅ Mapa de classes salvo em: {caminho_classes}")

    caminho_conf = out_dir / f"confianca_agri_pasto_ilp_{stem}.tif"
    p_conf = profile.copy()
    p_conf.update(count=1, dtype="float32", nodata=np.nan)
    with rasterio.open(caminho_conf, "w", **p_conf) as dst:
        dst.write(conf, 1)
    print(f"✅ Mapa de confiança (prob. máxima) salvo em: {caminho_conf}")

    valores, contagens = np.unique(mapa[mapa != NODATA_CLASSE], return_counts=True)
    print("\nDistribuição de pixels classificados:")
    for v, c in sorted(zip(valores, contagens), key=lambda x: -x[1]):
        print(f"  {NOMES_CLASSE.get(int(v), v):12s} {c:>12,} pixels ({c / contagens.sum():.1%})")
