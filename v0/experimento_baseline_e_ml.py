import time
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ==========================================
# CONFIGURAÇÕES
# ==========================================
PASTA_DATASET = Path("dataset_ela")
TAMANHO_PADRAO = (256, 256)  # Padroniza a escala para extração de textura
CLASSES = {"autentica": 0, "adulterada": 1}


def extrair_atributos(caminho_img: Path) -> tuple[float, np.ndarray]:
    """
    Extrai:
    1) Um valor escalar (desvio padrão do brilho) para o ELA Tradicional (Baseline).
    2) Um vetor completo de estatísticas + textura GLCM para o Machine Learning.
    """
    with Image.open(caminho_img) as img:
        img_rgb = img.convert("RGB").resize(TAMANHO_PADRAO)

    arr_rgb = np.array(img_rgb, dtype=np.float32)
    arr_gray = np.array(img_rgb.convert("L"), dtype=np.uint8)

    # --- Métrica simples para o Baseline Tradicional ---
    # Imagens adulteradas costumam ter maior dispersão de brilho no mapa ELA
    metrica_baseline = float(np.std(arr_gray))

    # --- Vetor de Atributos para Machine Learning ---
    atributos = []

    # 1. Estatísticas globais em escala de cinza (média, desvio padrão, percentil 95, máximo)
    atributos.extend([
        np.mean(arr_gray),
        np.std(arr_gray),
        np.percentile(arr_gray, 95),
        np.max(arr_gray),
    ])

    # 2. Estatísticas por canal de cor (R, G, B)
    for canal in range(3):
        c = arr_rgb[:, :, canal]
        atributos.extend([np.mean(c), np.std(c), np.percentile(c, 95)])

    # 3. Atributos de Textura (GLCM)
    # Quantiza de 256 para 64 níveis de cinza para acelerar o cálculo e reduzir ruído
    gray_quantizado = (arr_gray // 4).astype(np.uint8)
    glcm = graycomatrix(
        gray_quantizado,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=64,
        symmetric=True,
        normed=True,
    )

    propriedades = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    for prop in propriedades:
        # Calcula a média nas 4 direções para cada distância (1 e 3 pixels)
        valores = graycoprops(glcm, prop)
        atributos.extend(np.mean(valores, axis=1).tolist())

    return metrica_baseline, np.array(atributos, dtype=np.float32)


def carregar_divisao(split: str):
    """Percorre train ou test e extrai os atributos de todas as imagens."""
    X_base, X_ml, y = [], [], []
    pasta_split = PASTA_DATASET / split

    for nome_classe, rotulo in CLASSES.items():
        arquivos = sorted((pasta_split / nome_classe).glob("*.png"))
        print(f"Extraindo atributos [{split} - {nome_classe}]: {len(arquivos)} imagens...")

        for arq in arquivos:
            val_base, vec_ml = extrair_atributos(arq)
            X_base.append(val_base)
            X_ml.append(vec_ml)
            y.append(rotulo)

    return np.array(X_base), np.array(X_ml), np.array(y)


def exibir_resultados(nome_modelo: str, y_true, y_pred, tempo_treino: float, tempo_teste: float):
    """Imprime as métricas padronizadas para a tabela comparativa do relatório."""
    acc = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, zero_division=0) * 100
    rec = recall_score(y_true, y_pred, zero_division=0) * 100
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100
    cm = confusion_matrix(y_true, y_pred)
    ms_por_img = (tempo_teste / len(y_true)) * 1000

    print(f"\n{'=' * 55}")
    print(f"RESULTADOS: {nome_modelo}")
    print(f"{'=' * 55}")
    print(f"Acurácia:        {acc:.2f}%")
    print(f"Precisão:        {prec:.2f}%")
    print(f"Recall (Sensib.): {rec:.2f}%")
    print(f"F1-Score:        {f1:.2f}%")
    print(f"Tempo Treino:    {tempo_treino:.3f} s")
    print(f"Inferência:      {ms_por_img:.3f} ms/imagem")
    print("Matriz de Confusão (Linhas=Real [Au, Tp] | Colunas=Previsto):")
    print(cm)


if __name__ == "__main__":
    t0 = time.time()
    X_base_train, X_ml_train, y_train = carregar_divisao("train")
    X_base_test, X_ml_test, y_test = carregar_divisao("test")
    print(f"\nExtração de atributos concluída em {time.time() - t0:.1f} segundos.")

    # ---------------------------------------------------------
    # ABORDAGEM 1: ELA Tradicional (Busca do Melhor Limiar)
    # ---------------------------------------------------------
    t_inicio = time.time()
    limiares = np.linspace(X_base_train.min(), X_base_train.max(), 200)
    melhor_limiar = 0.0
    melhor_f1 = -1.0

    for t in limiares:
        preds_train = (X_base_train >= t).astype(int)
        score = f1_score(y_train, preds_train, zero_division=0)
        if score > melhor_f1:
            melhor_f1 = score
            melhor_limiar = t
    tempo_treino_base = time.time() - t_inicio

    t_inicio = time.time()
    y_pred_base = (X_base_test >= melhor_limiar).astype(int)
    tempo_teste_base = time.time() - t_inicio

    exibir_resultados(
        f"1. ELA Tradicional (Limiar Std >= {melhor_limiar:.2f})",
        y_test,
        y_pred_base,
        tempo_treino_base,
        tempo_teste_base,
    )

    # ---------------------------------------------------------
    # ABORDAGEM 2A: ELA + GLCM + Random Forest
    # ---------------------------------------------------------
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    t_inicio = time.time()
    rf.fit(X_ml_train, y_train)
    tempo_treino_rf = time.time() - t_inicio

    t_inicio = time.time()
    y_pred_rf = rf.predict(X_ml_test)
    tempo_teste_rf = time.time() - t_inicio

    exibir_resultados("2A. ELA + GLCM + Random Forest", y_test, y_pred_rf, tempo_treino_rf, tempo_teste_rf)

    # ---------------------------------------------------------
    # ABORDAGEM 2B: ELA + GLCM + SVM (Kernel RBF)
    # ---------------------------------------------------------
    # StandardScaler é obrigatório no SVM para equalizar escalas entre contraste e homogeneidade
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42))
    t_inicio = time.time()
    svm.fit(X_ml_train, y_train)
    tempo_treino_svm = time.time() - t_inicio

    t_inicio = time.time()
    y_pred_svm = svm.predict(X_ml_test)
    tempo_teste_svm = time.time() - t_inicio

    exibir_resultados("2B. ELA + GLCM + SVM (RBF)", y_test, y_pred_svm, tempo_treino_svm, tempo_teste_svm)