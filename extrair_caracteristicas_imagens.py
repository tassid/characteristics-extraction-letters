#!/usr/bin/env python3
"""
Script para extrair características de imagens
Extrai: classe, características estruturais, estatísticas e GLCM
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.feature import graycomatrix, graycoprops
from skimage import measure
import os


def extrair_caracteristicas_estruturais(imagem_gray, imagem_bin):
    """
    Extrai características estruturais da imagem
    """
    # Encontrar contornos
    contornos, _ = cv2.findContours(imagem_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contornos) > 0:
        # Pegar o maior contorno
        maior_contorno = max(contornos, key=cv2.contourArea)

        # Características estruturais
        area = cv2.contourArea(maior_contorno)
        perimetro = cv2.arcLength(maior_contorno, True)

        # Evitar divisão por zero
        if perimetro > 0:
            circularidade = (4 * np.pi * area) / (perimetro ** 2)
        else:
            circularidade = 0

        # Momentos para excentricidade
        momentos = cv2.moments(maior_contorno)
        if momentos['m00'] != 0:
            mu20 = momentos['mu20'] / momentos['m00']
            mu02 = momentos['mu02'] / momentos['m00']
            mu11 = momentos['mu11'] / momentos['m00']

            # Excentricidade
            denominador = mu20 + mu02 + np.sqrt((mu20 - mu02) ** 2 + 4 * mu11 ** 2)
            if denominador != 0:
                excentricidade = (mu20 + mu02 - np.sqrt((mu20 - mu02) ** 2 + 4 * mu11 ** 2)) / denominador
            else:
                excentricidade = 0
        else:
            excentricidade = 0
    else:
        area = 0
        perimetro = 0
        circularidade = 0
        excentricidade = 0

    return {
        'area': area,
        'perimetro': perimetro,
        'circularidade': circularidade,
        'excentricidade': excentricidade
    }


def extrair_estatisticas(imagem_gray):
    """
    Extrai estatísticas da imagem
    """
    return {
        'media': np.mean(imagem_gray),
        'desvio_padrao': np.std(imagem_gray),
        'mediana': np.median(imagem_gray),
        'variancia': np.var(imagem_gray),
        'valor_min': np.min(imagem_gray),
        'valor_max': np.max(imagem_gray)
    }


def extrair_glcm(imagem_gray):
    """
    Extrai características da GLCM (Gray-Level Co-occurrence Matrix)
    """
    # Normalizar imagem para 0-255 se necessário
    if imagem_gray.max() <= 1.0:
        imagem_gray = (imagem_gray * 255).astype(np.uint8)

    # Reduzir níveis de cinza para acelerar o processamento
    imagem_gray = (imagem_gray // 32).astype(np.uint8)

    # Calcular GLCM
    # Distância = 1, ângulos = [0, 45, 90, 135] graus
    distancias = [1]
    angulos = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    glcm = graycomatrix(imagem_gray, distancias, angulos, levels=8, symmetric=True, normed=True)

    # Extrair propriedades
    contraste = graycoprops(glcm, 'contrast')[0, 0]
    dissimilaridade = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneidade = graycoprops(glcm, 'homogeneity')[0, 0]
    energia = graycoprops(glcm, 'energy')[0, 0]
    correlacao = graycoprops(glcm, 'correlation')[0, 0]
    asm = graycoprops(glcm, 'ASM')[0, 0]

    return {
        'glcm_contraste': contraste,
        'glcm_dissimilaridade': dissimilaridade,
        'glcm_homogeneidade': homogeneidade,
        'glcm_energia': energia,
        'glcm_correlacao': correlacao,
        'glcm_asm': asm
    }


def obter_classe(caminho_arquivo):
    """
    Extrai a classe da imagem baseado no nome do arquivo ou diretório pai
    """
    # Opção 1: Classe pelo nome do diretório pai
    classe = Path(caminho_arquivo).parent.name

    # Opção 2: Classe pelo prefixo do nome do arquivo
    # nome_arquivo = Path(caminho_arquivo).stem
    # classe = nome_arquivo.split('_')[0]  # Assume formato: CLASSE_001.jpg

    return classe


def processar_imagem(caminho_imagem):
    """
    Processa uma imagem e extrai todas as características
    """
    # Ler imagem
    imagem = cv2.imread(str(caminho_imagem))

    if imagem is None:
        print(f"Erro ao ler: {caminho_imagem}")
        return None

    # Converter para escala de cinza
    imagem_gray = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    # Binarizar para características estruturais
    _, imagem_bin = cv2.threshold(imagem_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Extrair classe
    classe = obter_classe(caminho_imagem)

    # Extrair características
    caracteristicas = {'classe': classe, 'arquivo': Path(caminho_imagem).name}

    # Características estruturais
    estruturais = extrair_caracteristicas_estruturais(imagem_gray, imagem_bin)
    caracteristicas.update(estruturais)

    # Estatísticas
    estatisticas = extrair_estatisticas(imagem_gray)
    caracteristicas.update(estatisticas)

    # GLCM
    glcm = extrair_glcm(imagem_gray)
    caracteristicas.update(glcm)

    return caracteristicas


def processar_diretorio(caminho_diretorio, extensoes=['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff', 'pgm']):
    """
    Processa todas as imagens em um diretório
    """
    caminho = Path(caminho_diretorio)

    if not caminho.exists():
        print(f"Diretório não encontrado: {caminho_diretorio}")
        return None

    # Encontrar todas as imagens
    imagens = []
    for ext in extensoes:
        imagens.extend(caminho.glob(f"*.{ext}"))
        imagens.extend(caminho.glob(f"*.{ext.upper()}"))

    # Também buscar em subdiretórios
    for ext in extensoes:
        imagens.extend(caminho.glob(f"**/*.{ext}"))
        imagens.extend(caminho.glob(f"**/*.{ext.upper()}"))

    # Remover duplicatas
    imagens = list(set(imagens))

    if not imagens:
        print(f"Nenhuma imagem encontrada em: {caminho_diretorio}")
        return None

    print(f"Encontradas {len(imagens)} imagens")

    # Processar cada imagem
    resultados = []
    for i, imagem in enumerate(imagens, 1):
        print(f"Processando {i}/{len(imagens)}: {imagem.name}")
        caracteristicas = processar_imagem(imagem)
        if caracteristicas:
            resultados.append(caracteristicas)

    # Criar DataFrame
    df = pd.DataFrame(resultados)

    # Reordenar colunas para facilitar visualização
    colunas_ordem = ['classe', 'arquivo',
                     'area', 'perimetro', 'circularidade', 'excentricidade',
                     'media', 'desvio_padrao', 'mediana', 'variancia',
                     'glcm_contraste', 'glcm_dissimilaridade',
                     'glcm_homogeneidade', 'glcm_energia']

    # Manter apenas colunas que existem
    colunas_ordem = [col for col in colunas_ordem if col in df.columns]
    outras_colunas = [col for col in df.columns if col not in colunas_ordem]

    df = df[colunas_ordem + outras_colunas]

    return df


def main():
    """
    Função principal
    """
    import sys

    # Verificar argumentos
    if len(sys.argv) < 2:
        print("Uso: python extrair_caracteristicas_imagens.py <DIRETORIO> [arquivo_saida.csv]")
        print("\nExemplo:")
        print("  python extrair_caracteristicas_imagens.py /caminho/para/imagens")
        print("  python extrair_caracteristicas_imagens.py /caminho/para/imagens resultado.csv")
        return

    diretorio = sys.argv[1]
    arquivo_saida = sys.argv[2] if len(sys.argv) > 2 else "caracteristicas_imagens.csv"

    # Processar diretório
    print(f"\nProcessando diretório: {diretorio}")
    print("=" * 60)

    df = processar_diretorio(diretorio)

    if df is not None and not df.empty:
        # Salvar resultados
        df.to_csv(arquivo_saida, index=False)
        print("=" * 60)
        print(f"\nResultados salvos em: {arquivo_saida}")
        print(f"Total de imagens processadas: {len(df)}")
        print("\nPrimeiras linhas:")
        print(df.head())
        print("\nResumo estatístico:")
        print(df.describe())
    else:
        print("\nNenhum resultado para salvar.")


if __name__ == "__main__":
    main()