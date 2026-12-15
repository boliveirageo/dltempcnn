import sys

sys.stdout.reconfigure(encoding="utf-8")

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
tf.config.experimental.enable_op_determinism()

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

NOMES_CLASSE = {1: "Agricultura", 2: "Pastagem", 3: "ILP", 4: "Outras"}

# Reaproveita build_autoencoder_1d + hiperparâmetros da variante
# agri_pasto_ilp do SSL - precisa ser a MESMA arquitetura usada no pré-treino.
_spec = importlib.util.spec_from_file_location(
    "tempcnn_ssl_agri_pasto_ilp", Path(__file__).resolve().parent / "train_model_tempcnn_ssl_agri_pasto_ilp.py"
)
_tempcnn_ssl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tempcnn_ssl)
build_autoencoder_1d = _tempcnn_ssl.build_autoencoder_1d
SSL_NUM_HEADS = _tempcnn_ssl.SSL_NUM_HEADS
SSL_FILTERS = _tempcnn_ssl.SSL_FILTERS
SSL_KERNEL_SIZES = _tempcnn_ssl.SSL_KERNEL_SIZES
SSL_N_BLOCOS = _tempcnn_ssl.SSL_N_BLOCOS
SSL_DROPOUT = _tempcnn_ssl.SSL_DROPOUT
SSL_L2 = _tempcnn_ssl.SSL_L2

DADOS_FINETUNE = r"C:\Users\Bernard\Documents\Projetos\ILPF\datasets\amostras\train\samples_iCLS_v3_70pct.csv"
INDICE_PREFIXO = "EVI2_"

PASTA_SAIDA = Path(r"C:\Users\Bernard\Documents\Projetos\ILPF\models\ssl_model\agri_pasto_ilp")
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

CAMINHO_PESOS_ENCODER = PASTA_SAIDA / "encoder_ssl.weights.h5"
CAMINHO_SCALER = PASTA_SAIDA / "scaler_evi2.pkl"
CAMINHO_MODEL_SAIDA = PASTA_SAIDA / "melhor_modelo_agri_pasto_ilp_ft.keras"


def build_ssl_classifier(encoder_model, input_shape: tuple, num_classes: int, freeze_encoder=False):
    """Acopla a cabeça de classificação multiclasse (classe: 4 categorias) ao Encoder pré-treinado."""
    encoder_model.trainable = not freeze_encoder

    inputs = layers.Input(shape=input_shape, name="Classifier_Input")
    features = encoder_model(inputs)

    x = layers.Flatten(name="Flatten_Features")(features)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='softmax', name="Output_Classe")(x)

    return Model(inputs=inputs, outputs=outputs, name="TempCNN_AgriPastoILP_FineTuned")


def augment_evi_series(X, y, multiplier=4, noise_std=0.1, clip_min=-5.0, clip_max=5.0):
    """
    Ruído gaussiano + mascaramento de 1 mês, calibrado pra escala normalizada
    (z-score, média 0, desvio 1) - mesmo padrão das outras variantes
    normalizadas do projeto.
    """
    X_aug, y_aug = list(X), list(y)

    for _ in range(multiplier):
        for series, label in zip(X, y):
            noise = np.random.normal(0, noise_std, series.shape)
            s_noisy = np.clip(series + noise, clip_min, clip_max)
            X_aug.append(s_noisy)
            y_aug.append(label)

            s_masked = series.copy()
            idx = np.random.randint(0, len(series))
            s_masked[idx] = np.mean(series)
            X_aug.append(s_masked)
            y_aug.append(label)

    return np.array(X_aug), np.array(y_aug)


if __name__ == '__main__':
    print("\n--- Iniciando Fine-Tuning (Agricultura/Pastagem/ILP/Outras, entrada normalizada) ---")

    df_labeled = pd.read_csv(DADOS_FINETUNE)
    print(f"Dados de fine-tuning: {DADOS_FINETUNE} -> {len(df_labeled)} amostras")

    X_labeled = df_labeled.loc[:, df_labeled.columns.str.startswith(INDICE_PREFIXO)]
    X_labeled = X_labeled.interpolate(method="linear", limit_direction="both", axis=1)
    colsNum = X_labeled.shape[1]

    # Usa o MESMO scaler ajustado no pré-treino SSL (não reajusta aqui).
    scaler = joblib.load(CAMINHO_SCALER)
    print(f"📏 Scaler carregado de: {CAMINHO_SCALER} (mesmo ajustado no pré-treino SSL)")
    X_norm = scaler.transform(X_labeled.to_numpy())
    X_labeled = X_norm.reshape(-1, colsNum, 1)

    label_encoder = LabelEncoder()
    y_labeled = label_encoder.fit_transform(df_labeled["classe"])
    num_classes = len(label_encoder.classes_)
    nomes_classes = [NOMES_CLASSE.get(c, str(c)) for c in label_encoder.classes_]

    print(f"\nClasses ({num_classes}): {nomes_classes}")
    print("Distribuição por classe:")
    print(df_labeled["classe"].map(NOMES_CLASSE).value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X_labeled, y_labeled, test_size=0.25, random_state=42, stratify=y_labeled
    )

    X_train_aug, y_train_aug = augment_evi_series(X_train, y_train, multiplier=3)

    _, encoder = build_autoencoder_1d(
        input_shape=(colsNum, 1), num_heads=SSL_NUM_HEADS, filters=SSL_FILTERS, kernel_sizes=SSL_KERNEL_SIZES,
        n_blocos=SSL_N_BLOCOS, dropout=SSL_DROPOUT, l2=SSL_L2,
    )
    encoder.load_weights(CAMINHO_PESOS_ENCODER)
    print(f"Pesos do encoder SSL carregados de: {CAMINHO_PESOS_ENCODER}")

    classifier = build_ssl_classifier(encoder, input_shape=(colsNum, 1), num_classes=num_classes, freeze_encoder=False)

    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class_weights = compute_class_weight("balanced", classes=np.unique(y_train_aug), y=y_train_aug)
    weights_dict = dict(enumerate(class_weights))

    history = classifier.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=16,
        class_weight=weights_dict,
        callbacks=[
            EarlyStopping(monitor='val_accuracy', mode='max', patience=20, restore_best_weights=True),
            ModelCheckpoint(CAMINHO_MODEL_SAIDA, monitor='val_accuracy', mode='max', save_best_only=True),
        ],
        verbose=1,
    )

    print(f"✅ Modelo fine-tuned salvo em: {CAMINHO_MODEL_SAIDA}")

    y_proba_test = classifier.predict(X_test, verbose=0)
    y_pred_test = np.argmax(y_proba_test, axis=1)

    print("\n--- [Avaliação] Conjunto de teste (interno, 25% do fine-tuning) ---")
    print(f"Treino: {len(X_train)} (ampliado p/ {len(X_train_aug)} com augmentação) | Teste: {len(X_test)}")
    print("\nMatriz de confusão (linhas=real, colunas=previsto):")
    print(pd.DataFrame(
        confusion_matrix(y_test, y_pred_test, labels=range(num_classes)),
        index=nomes_classes, columns=nomes_classes,
    ).to_string())
    print()
    print(classification_report(
        y_test, y_pred_test, labels=range(num_classes), target_names=nomes_classes, digits=3, zero_division=0,
    ))
