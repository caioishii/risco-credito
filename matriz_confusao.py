# Gera imagens/matriz_confusao.png com o modelo já salvo (não treina de novo).
import json

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from dados import carregar_dados

modelo = joblib.load("modelo/modelo.joblib")
with open("modelo/metricas.json", encoding="utf-8") as arquivo:
    limiar = json.load(arquivo)["limiar"]

df = carregar_dados("data/german.csv", "data/dicionario.csv")
X = df.drop(columns="classe")
y = (df["classe"] == 2).astype(int)  # 1 = mau pagador, 0 = bom pagador

# Mesma divisão do notebook 02, para usar só clientes que o modelo não viu no treino
_, X_teste, _, y_teste = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
previsto = (modelo.predict_proba(X_teste)[:, 1] >= limiar).astype(int)

fig, eixo = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_teste, previsto, display_labels=["bom", "mau"], cmap="Blues", ax=eixo, colorbar=False,
    text_kw={"fontsize": 16},
)
eixo.set_title(f"Teste com 200 clientes, limiar de {str(limiar).replace('.', ',')}")
eixo.set_xlabel("previsto pelo modelo")
eixo.set_ylabel("real")
fig.savefig("imagens/matriz_confusao.png", dpi=120, bbox_inches="tight")
