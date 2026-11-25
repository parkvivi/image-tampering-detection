import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ==========================================
# CONFIGURAÇÕES OTIMIZADAS PARA CPU
# ==========================================
PASTA_DATASET = Path("dataset_ela")
BATCH_SIZE = 32          # Tamanho de lote equilibrado para memória RAM
EPOCAS = 6               # Com Transfer Learning, 6 épocas já convergem bem
TAXA_APRENDIZADO = 0.001
SEED = 42

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def carregar_dados():
    """Carrega as imagens ELA e alinha os rótulos com os scripts anteriores."""
    # Transformações padrão exigidas pela MobileNetV2 pré-treinada na ImageNet
    transformacoes = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=PASTA_DATASET / "train", transform=transformacoes)
    test_dataset = datasets.ImageFolder(root=PASTA_DATASET / "test", transform=transformacoes)

    # O ImageFolder ordena alfabeticamente ('adulterada'=0, 'autentica'=1).
    # Invertemos para manter o padrão do experimento: autentica=0, adulterada=1.
    idx_adulterada = train_dataset.class_to_idx["adulterada"]
    remapear = lambda y: 1 if y == idx_adulterada else 0
    train_dataset.target_transform = remapear
    test_dataset.target_transform = remapear

    # num_workers=0 evita sobrecarga de processos e consumo extra de RAM em CPUs locais
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return train_loader, test_loader, len(train_dataset), len(test_dataset)


def construir_mobilenet():
    """Carrega a MobileNetV2 pré-treinada e congela o extrator de características."""
    pesos = models.MobileNet_V2_Weights.DEFAULT
    modelo = models.mobilenet_v2(weights=pesos)

    # Congela toda a rede base (evita calcular gradientes pesados na CPU)
    for param in modelo.features.parameters():
        param.requires_grad = False

    # Substitui apenas a última camada para saída binária (Autêntica vs Adulterada)
    num_features = modelo.classifier[1].in_features
    modelo.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(num_features, 2),
    )

    return modelo.to(DEVICE)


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
    print(f"Tempo Treino:    {tempo_treino:.2f} s")
    print(f"Inferência:      {ms_por_img:.3f} ms/imagem")
    print("Matriz de Confusão (Linhas=Real [Au, Tp] | Colunas=Previsto):")
    print(cm)


if __name__ == "__main__":
    print(f"Executando em: {DEVICE}")
    train_loader, test_loader, n_train, n_test = carregar_dados()
    print(f"Imagens carregadas -> Treino: {n_train} | Teste: {n_test}\n")

    modelo = construir_mobilenet()
    criterio = nn.CrossEntropyLoss()
    # Otimizador atualiza apenas os pesos da camada final (classifier)
    otimizador = optim.Adam(modelo.classifier.parameters(), lr=TAXA_APRENDIZADO)

    # ---------------------------------------------------------
    # TREINAMENTO
    # ---------------------------------------------------------
    t_inicio_treino = time.time()
    total_lotes = len(train_loader)

    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        modelo.features.eval()  # Mantém estatísticas de BatchNorm congeladas (mais rápido na CPU)
        perda_acumulada = 0.0
        acertos = 0

        for lote_idx, (imagens, rotulos) in enumerate(train_loader, start=1):
            imagens, rotulos = imagens.to(DEVICE), rotulos.to(DEVICE)

            otimizador.zero_grad()
            saidas = modelo(imagens)
            perda = criterio(saidas, rotulos)
            perda.backward()
            otimizador.step()

            perda_acumulada += perda.item() * imagens.size(0)
            _, previsoes = torch.max(saidas, 1)
            acertos += (previsoes == rotulos).sum().item()

            # Feedback visual a cada 50 lotes para acompanhar o progresso na CPU
            if lote_idx % 50 == 0 or lote_idx == total_lotes:
                print(
                    f"Época [{epoca}/{EPOCAS}] - Lote [{lote_idx}/{total_lotes}] "
                    f"- Loss: {perda.item():.4f}"
                )

        acc_epoca = (acertos / n_train) * 100
        print(f"--> Fim da Época {epoca}: Acurácia Treino = {acc_epoca:.2f}%\n")

    tempo_treino = time.time() - t_inicio_treino

    # Salva os pesos treinados para uso futuro (ex: testes de robustez)
    torch.save(modelo.state_dict(), "mobilenetv2_ela.pth")

    # ---------------------------------------------------------
    # AVALIAÇÃO NO CONJUNTO DE TESTE (20%)
    # ---------------------------------------------------------
    modelo.eval()
    y_true, y_pred = [], []

    t_inicio_teste = time.time()
    with torch.no_grad():
        for imagens, rotulos in test_loader:
            imagens = imagens.to(DEVICE)
            saidas = modelo(imagens)
            _, previsoes = torch.max(saidas, 1)

            y_true.extend(rotulos.numpy())
            y_pred.extend(previsoes.cpu().numpy())
    tempo_teste = time.time() - t_inicio_teste

    exibir_resultados(
        "3. ELA + MobileNetV2 (Transfer Learning)",
        np.array(y_true),
        np.array(y_pred),
        tempo_treino,
        tempo_teste,
    )