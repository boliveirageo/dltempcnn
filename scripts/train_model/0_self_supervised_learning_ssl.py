import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys

sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler

tf.config.experimental.enable_op_determinism()

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# Mesmos hiperparâmetros vencedores da busca em grade, usados em todas as
# variantes do SSL. train_finetunning_model_agri_pasto_ilp.py importa estas
# constantes pra reconstruir o encoder com a MESMA arquitetura.
SSL_NUM_HEADS = 3
SSL_FILTERS = 16
SSL_KERNEL_SIZES = (3, 5, 7)
SSL_N_BLOCOS = 2
SSL_DROPOUT = 0.2
SSL_L2 = 1e-6

DADOS_SSL = r"C:\Users\Bernard\Documents\Projetos\ILPF\datasets\amostras\train\samples_iCLS_v3_70pct.csv"
INDICE_PREFIXO = "EVI2_"

PASTA_SAIDA = Path(r"C:\Users\Bernard\Documents\Projetos\ILPF\models\ssl_model\agri_pasto_ilp")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

CAMINHO_PESOS = PASTA_SAIDA / "encoder_ssl.weights.h5"
CAMINHO_AUTOENCODER = PASTA_SAIDA / "autoencoder_ssl.keras"
CAMINHO_SCALER = PASTA_SAIDA / "scaler_evi2.pkl"

EPOCHS = 100
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2


def bloco_tempcnn(x, filtros, kernel, dropout=0.5, l2=1e-6, nome=None):
    """Conv1D -> BatchNorm -> ReLU -> Dropout (bloco da TempCNN)."""
    x = layers.Conv1D(filtros, kernel_size=kernel, padding="same",
                      kernel_regularizer=regularizers.l2(l2), name=nome)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    return x


def build_autoencoder_1d(
    input_shape: tuple, num_heads: int = 2, filters: int = 32, kernel_sizes=(3, 5), n_blocos: int = 1,
    dropout: float = 0.5, l2: float = 1e-6,
):
    """Mesma arquitetura (encoder multi-cabeça + decoder) das outras variantes."""
    if len(kernel_sizes) != num_heads:
        raise ValueError(f"num_heads={num_heads} não bate com len(kernel_sizes)={len(kernel_sizes)}")

    inputs = layers.Input(shape=input_shape, name="EVI_Input")

    cabecas = []
    for i, k in enumerate(kernel_sizes, start=1):
        h = inputs
        for j in range(1, n_blocos + 1):
            h = bloco_tempcnn(h, filters, k, dropout, l2, nome=f"cabeca{i}_conv{j}")
        cabecas.append(h)

    latent_space = cabecas[0] if len(cabecas) == 1 else layers.Concatenate(name="Espaco_Latente")(cabecas)

    dec = layers.Conv1D(filters, kernel_size=3, padding="same", activation="relu")(latent_space)
    dec = layers.BatchNormalization()(dec)
    reconstructed_output = layers.Conv1D(1, kernel_size=3, padding='same', activation='linear', name="Reconstrucao_EVI")(dec)

    autoencoder = Model(inputs=inputs, outputs=reconstructed_output, name="Autoencoder_SSL_AgriPastoILP")
    encoder = Model(inputs=inputs, outputs=latent_space, name="Encoder_TempCNN_AgriPastoILP")

    return autoencoder, encoder


if __name__ == '__main__':
    df = pd.read_csv(DADOS_SSL)
    X_unlabeled = df.loc[:, df.columns.str.startswith(INDICE_PREFIXO)]
    X_unlabeled = X_unlabeled.interpolate(method="linear", limit_direction="both", axis=1)

    # NORMALIZAÇÃO: StandardScaler por mês (coluna), ajustado nestes mesmos
    # 70% usados no pré-treino.
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_unlabeled.to_numpy())
    joblib.dump(scaler, CAMINHO_SCALER)
    print(f"📏 Scaler ajustado em {X_norm.shape[0]} amostras / {X_norm.shape[1]} meses e salvo em: {CAMINHO_SCALER}")

    X_unlabeled = X_norm[..., np.newaxis]
    print(f"Dados de SSL: {DADOS_SSL} -> {X_unlabeled.shape[0]} amostras, {X_unlabeled.shape[1]} meses (normalizados)")

    colsNum = X_unlabeled.shape[1]
    print("--- Iniciando Pré-Treinamento Auto-Supervisionado (Agricultura/Pastagem/ILP/Outras) ---")
    autoencoder, encoder = build_autoencoder_1d(
        input_shape=(colsNum, 1), num_heads=SSL_NUM_HEADS, filters=SSL_FILTERS,
        kernel_sizes=SSL_KERNEL_SIZES, n_blocos=SSL_N_BLOCOS,
        dropout=SSL_DROPOUT, l2=SSL_L2,
    )

    autoencoder.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )

    autoencoder.fit(
        X_unlabeled, X_unlabeled,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=[EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)],
        verbose=1,
    )

    autoencoder.save(CAMINHO_AUTOENCODER)
    encoder.save_weights(CAMINHO_PESOS)

    print(f"✅ Autoencoder SSL salvo em: {CAMINHO_AUTOENCODER}")
    print(f"✅ Pesos do Encoder salvos em: {CAMINHO_PESOS}")
