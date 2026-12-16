# Converte o arquivo original da UCI (german.data) para CSV com nomes de colunas.
# O arquivo original separa os valores por espaço e não tem cabeçalho.
import pandas as pd

colunas = [
    "status_conta",
    "duracao_meses",
    "historico_credito",
    "finalidade",
    "valor_credito",
    "poupanca",
    "tempo_emprego",
    "taxa_parcela",
    "sexo_estado_civil",
    "outros_devedores",
    "tempo_residencia",
    "propriedade",
    "idade",
    "outros_parcelamentos",
    "moradia",
    "qtd_creditos",
    "emprego",
    "dependentes",
    "telefone",
    "trabalhador_estrangeiro",
    "classe",  # 1 = bom pagador, 2 = mau pagador
]

df = pd.read_csv("data/german.data", sep=" ", header=None, names=colunas)
df.to_csv("data/german.csv", index=False)
print(f"Arquivo salvo: {df.shape[0]} linhas e {df.shape[1]} colunas")
