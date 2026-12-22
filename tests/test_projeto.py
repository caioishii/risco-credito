import json

import joblib
import pandas as pd

from dados import carregar_dados
from decisao import classificar

CSV = "data/german.csv"
DICIONARIO = "data/dicionario.csv"


def test_carregar_dados_troca_os_codigos():
    df = carregar_dados(CSV, DICIONARIO)
    dicionario = pd.read_csv(DICIONARIO)

    assert len(df) == 1000
    for coluna, linhas in dicionario.groupby("coluna"):
        # Um código sem significado viraria nulo e também falharia aqui
        assert set(df[coluna]) <= set(linhas["significado"])


def test_modelo_salvo_devolve_probabilidade():
    modelo = joblib.load("modelo/modelo.joblib")
    clientes = carregar_dados(CSV, DICIONARIO).drop(columns="classe")

    probabilidades = modelo.predict_proba(clientes)[:, 1]
    assert len(probabilidades) == 1000
    assert ((probabilidades >= 0) & (probabilidades <= 1)).all()


def test_limiar_separa_bom_e_mau_pagador():
    with open("modelo/metricas.json", encoding="utf-8") as arquivo:
        limiar = json.load(arquivo)["limiar"]

    assert classificar(limiar - 0.001, limiar) == "bom pagador"
    assert classificar(limiar, limiar) == "mau pagador"
    assert classificar(limiar + 0.001, limiar) == "mau pagador"
