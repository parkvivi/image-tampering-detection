import io
import os
import random
from pathlib import Path
from PIL import Image, ImageChops, ImageEnhance

# ==========================================
# CONFIGURAÇÕES DO EXPERIMENTO
# ==========================================
PASTA_AUTENTICAS = "CASIA2/Au"          # Caminho para a pasta 'Au' do dataset
PASTA_ADULTERADAS = "CASIA2/Tp"         # Caminho para a pasta 'Tp' do dataset
PASTA_SAIDA = "dataset_ela"             # Onde os mapas ELA serão salvos

QUALIDADE_JPEG = 90                     # Qualidade de recompressão padrão do ELA
ESCALA_BRILHO = 15                      # Fator fixo para amplificar as diferenças
PROPORCAO_TREINO = 0.8                  # 80% treino, 20% teste
LIMITE_POR_CLASSE = None                # Ex: coloque 1000 para testar rápido, ou None para usar tudo
SEED = 42                               # Garante que a divisão treino/teste seja reproduzível

EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def gerar_mapa_ela(caminho_imagem: Path, qualidade: int = 90, escala: int = 15) -> Image.Image:
    """Gera o mapa ELA de uma imagem inteiramente em memória."""
    with Image.open(caminho_imagem) as img:
        original = img.convert("RGB")

    # Re-comprime para JPEG em memória (evita criar arquivos temporários no disco)
    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=qualidade)
    buffer.seek(0)

    with Image.open(buffer) as recomprimida:
        diferenca = ImageChops.difference(original, recomprimida)

    # Amplifica o sinal de erro com escala fixa
    ela_img = ImageEnhance.Brightness(diferenca).enhance(escala)
    return ela_img


def listar_imagens(pasta: str) -> list[Path]:
    """Lista todas as imagens válidas dentro de um diretório."""
    diretorio = Path(pasta)
    if not diretorio.exists():
        raise FileNotFoundError(f"Diretório não encontrado: {diretorio.resolve()}")

    arquivos = [
        arq for arq in diretorio.iterdir()
        if arq.is_file() and arq.suffix.lower() in EXTENSOES_VALIDAS
    ]
    return sorted(arquivos)


def processar_classe(arquivos: list[Path], nome_classe: str):
    """Divide os arquivos em treino/teste, gera o ELA e salva em PNG."""
    random.seed(SEED)
    arquivos_embaralhados = arquivos.copy()
    random.shuffle(arquivos_embaralhados)

    if LIMITE_POR_CLASSE:
        arquivos_embaralhados = arquivos_embaralhados[:LIMITE_POR_CLASSE]

    ponto_corte = int(len(arquivos_embaralhados) * PROPORCAO_TREINO)
    divisoes = {
        "train": arquivos_embaralhados[:ponto_corte],
        "test": arquivos_embaralhados[ponto_corte:],
    }

    for split, lista_arqs in divisoes.items():
        destino_dir = Path(PASTA_SAIDA) / split / nome_classe
        destino_dir.mkdir(parents=True, exist_ok=True)

        total = len(lista_arqs)
        erros = 0

        for idx, caminho_img in enumerate(lista_arqs, start=1):
            try:
                ela_img = gerar_mapa_ela(caminho_img, QUALIDADE_JPEG, ESCALA_BRILHO)
                # Salva como .png (sem perdas) para não destruir o padrão ELA
                nome_saida = f"{caminho_img.stem}_ela.png"
                ela_img.save(destino_dir / nome_saida, format="PNG")
            except Exception as e:
                erros += 1
                print(f"[AVISO] Falha ao processar {caminho_img.name}: {e}")

            if idx % 250 == 0 or idx == total:
                print(f"[{nome_classe.upper()} - {split}] Processadas: {idx}/{total} (Erros: {erros})")


if __name__ == "__main__":
    print("Iniciando geração do dataset ELA...")
    imgs_au = listar_imagens(PASTA_AUTENTICAS)
    imgs_tp = listar_imagens(PASTA_ADULTERADAS)

    print(f"Encontradas: {len(imgs_au)} autênticas | {len(imgs_tp)} adulteradas\n")

    processar_classe(imgs_au, "autentica")
    print("-" * 50)
    processar_classe(imgs_tp, "adulterada")
    print("\nConcluído! Dataset ELA pronto para os modelos.")