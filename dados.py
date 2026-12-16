import pandas as pd


def carregar_dados(caminho_csv, caminho_dicionario):
    # Lê o CSV e troca os códigos (A11, A12...) pelos significados do dicionário
    df = pd.read_csv(caminho_csv)
    dicionario = pd.read_csv(caminho_dicionario)

    for coluna in dicionario["coluna"].unique():
        linhas = dicionario[dicionario["coluna"] == coluna]
        mapa = dict(zip(linhas["codigo"], linhas["significado"]))
        df[coluna] = df[coluna].map(mapa)

    return df
