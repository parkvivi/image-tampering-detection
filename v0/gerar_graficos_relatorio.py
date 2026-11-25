import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. COLE AQUI AS MATRIZES DE CONFUSÃO IMPRESSAS NO TERMINAL PELOS SCRIPTS
# Formato: [[TN, FP],   -> Linha 0: Imagens Reais Autênticas (Au)
#           [FN, TP]]   -> Linha 1: Imagens Reais Adulteradas (Tp)
# (Os valores abaixo são exemplos ilustrativos — substitua pelos seus resultados)
# ==============================================================================
MATRIZES_CONFUSAO = {
    "1. ELA Tradicional\n(Limiar Fixo)": np.array([
        [401, 1098],
        [26, 999],
    ]),
    "2A. ELA + GLCM\n(Random Forest)": np.array([
        [1296, 203],
        [161, 864],
    ]),
    "2B. ELA + GLCM\n(SVM RBF)": np.array([
        [1298, 201],
        [127, 898],
    ]),
    "3. ELA + CNN\n(MobileNetV2)": np.array([
        [1344, 155],
        [186, 839],
    ]),
}

CLASSES = ["Autêntica", "Adulterada"]


def calcular_metricas(cm: np.ndarray) -> dict[str, float]:
    """Deriva Acurácia, Precisão, Recall e F1-Score direto da matriz 2x2."""
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    acuracia = ((tp + tn) / total) * 100
    precisao = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0.0
    f1 = (2 * precisao * recall) / (precisao + recall) if (precisao + recall) > 0 else 0.0

    return {
        "acuracia": acuracia,
        "precisao": precisao,
        "recall": recall,
        "f1": f1,
    }


def plotar_matrizes_lado_a_lado(matrizes: dict[str, np.ndarray], arquivo_saida: str):
    """Gera uma figura com todas as matrizes de confusão alinhadas horizontalmente."""
    sns.set_theme(style="white", font_scale=1.05)
    n_modelos = len(matrizes)
    fig, axes = plt.subplots(1, n_modelos, figsize=(4.5 * n_modelos, 4.6), sharey=True)

    if n_modelos == 1:
        axes = [axes]

    for idx, (ax, (nome, cm)) in enumerate(zip(axes, matrizes.items())):
        # Calcula porcentagem por linha (taxa de acerto/erro dentro de cada classe real)
        soma_linhas = cm.sum(axis=1, keepdims=True)
        porcentagens = np.divide(cm, soma_linhas, where=soma_linhas != 0) * 100

        # Monta rótulos combinando contagem absoluta e percentual: ex. "458\n(91.6%)"
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({porcentagens[i, j]:.1f}%)"

        sns.heatmap(
            porcentagens,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            square=True,
            linewidths=1.5,
            linecolor="white",
            annot_kws={"size": 11, "weight": "bold"},
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            ax=ax,
        )

        ax.set_title(nome, fontsize=11.5, fontweight="bold", pad=12)
        ax.set_xlabel("Classe Prevista", fontsize=10.5, labelpad=8)
        if idx == 0:
            ax.set_ylabel("Classe Real", fontsize=10.5, labelpad=8)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Comparação das Matrizes de Confusão no Conjunto de Teste (CASIA v2.0)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(arquivo_saida, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Gráfico salvo em: {arquivo_saida}")


def plotar_barras_comparativas(matrizes: dict[str, np.ndarray], arquivo_saida: str):
    """Gera gráfico de barras agrupadas comparando Acurácia e F1-Score."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    nomes = list(matrizes.keys())
    acuracias = []
    f1_scores = []

    print("\nResumo Consolidado para a Tabela do Relatório:")
    print("-" * 68)
    print(f"{'Abordagem':<32} | {'Acurácia':>8} | {'Precisão':>8} | {'Recall':>8} | {'F1-Score':>8}")
    print("-" * 68)

    for nome, cm in matrizes.items():
        m = calcular_metricas(cm)
        acuracias.append(m["acuracia"])
        f1_scores.append(m["f1"])
        nome_limpo = nome.replace("\n", " ")
        print(
            f"{nome_limpo:<32} | {m['acuracia']:>7.2f}% | {m['precisao']:>7.2f}% | "
            f"{m['recall']:>7.2f}% | {m['f1']:>7.2f}%"
        )
    print("-" * 68)

    x = np.arange(len(nomes))
    largura = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    barras_acc = ax.bar(
        x - largura / 2,
        acuracias,
        largura,
        label="Acurácia (%)",
        color="#2b5c8f",
        edgecolor="white",
    )
    barras_f1 = ax.bar(
        x + largura / 2,
        f1_scores,
        largura,
        label="F1-Score (%)",
        color="#e07a3f",
        edgecolor="white",
    )

    # Adiciona o valor numérico exato no topo de cada barra
    ax.bar_label(barras_acc, fmt="%.1f%%", padding=4, fontsize=9.5, fontweight="bold")
    ax.bar_label(barras_f1, fmt="%.1f%%", padding=4, fontsize=9.5, fontweight="bold")

    ax.set_ylabel("Desempenho (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Evolução do Desempenho: ELA Tradicional vs. Modelos de Aprendizado de Máquina",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(nomes, fontsize=10)
    ax.set_ylim(0, 108)  # Espaço extra no topo para os rótulos não cortarem
    ax.legend(frameon=True, facecolor="white", fontsize=10.5, loc="lower right")

    sns.despine(top=True, right=True)
    plt.tight_layout()
    plt.savefig(arquivo_saida, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Gráfico salvo em: {arquivo_saida}")


if __name__ == "__main__":
    plotar_matrizes_lado_a_lado(MATRIZES_CONFUSAO, "matrizes_confusao.png")
    plotar_barras_comparativas(MATRIZES_CONFUSAO, "comparacao_metricas.png")