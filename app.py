import json

import joblib
import pandas as pd
import streamlit as st

from dados import carregar_dados
from decisao import classificar

ROTULOS = {
    "status_conta": "Status da conta corrente",
    "duracao_meses": "Duração do crédito (meses)",
    "historico_credito": "Histórico de crédito",
    "finalidade": "Finalidade do crédito",
    "valor_credito": "Valor do crédito (DM)",
    "poupanca": "Poupança",
    "tempo_emprego": "Tempo no emprego atual",
    "taxa_parcela": "Parcela em % da renda (1 a 4)",
    "sexo_estado_civil": "Sexo e estado civil",
    "outros_devedores": "Outros devedores ou fiadores",
    "tempo_residencia": "Tempo na residência atual (1 a 4)",
    "propriedade": "Propriedade",
    "idade": "Idade",
    "outros_parcelamentos": "Outros parcelamentos",
    "moradia": "Moradia",
    "qtd_creditos": "Créditos neste banco",
    "emprego": "Emprego",
    "dependentes": "Dependentes",
    "telefone": "Tem telefone",
    "trabalhador_estrangeiro": "Trabalhador estrangeiro",
}

PRINCIPAIS = ["status_conta", "duracao_meses", "valor_credito", "historico_credito",
              "finalidade", "poupanca", "tempo_emprego", "idade"]

NUMERICAS = ["duracao_meses", "valor_credito", "taxa_parcela", "tempo_residencia",
             "idade", "qtd_creditos", "dependentes"]


@st.cache_resource
def carregar_modelo():
    return joblib.load("modelo/modelo.joblib")


@st.cache_data
def carregar_base():
    # A base é usada só para montar as opções e os valores iniciais do formulário
    return carregar_dados("data/german.csv", "data/dicionario.csv").drop(columns="classe")


def carregar_metricas():
    with open("modelo/metricas.json", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def campo(coluna, base):
    # Numéricas viram caixa de número; categóricas viram lista com as opções da base
    if coluna in NUMERICAS:
        return st.number_input(
            ROTULOS[coluna],
            min_value=int(base[coluna].min()),
            max_value=int(base[coluna].max()),
            value=int(base[coluna].median()),
            step=1,
        )
    opcoes = sorted(base[coluna].unique())
    mais_comum = base[coluna].mode()[0]
    return st.selectbox(ROTULOS[coluna], opcoes, index=opcoes.index(mais_comum))


def formatar(numero):
    return f"{numero:.3f}".replace(".", ",")


st.set_page_config(page_title="Risco de crédito")
st.title("Risco de crédito")
st.write("Modelo treinado com o dataset German Credit (UCI) que estima se um cliente vai ser bom ou mau pagador.")

modelo = carregar_modelo()
base = carregar_base()
metricas = carregar_metricas()
limiar = metricas["limiar"]

aba_simular, aba_modelo = st.tabs(["Simular cliente", "Sobre o modelo"])

with aba_simular:
    with st.form("cliente"):
        cliente = {}
        coluna_esq, coluna_dir = st.columns(2)
        for i, coluna in enumerate(PRINCIPAIS):
            with coluna_esq if i % 2 == 0 else coluna_dir:
                cliente[coluna] = campo(coluna, base)

        with st.expander("Outros campos (já preenchidos com o valor mais comum da base)"):
            for coluna in base.columns:
                if coluna not in PRINCIPAIS:
                    cliente[coluna] = campo(coluna, base)

        calcular = st.form_submit_button("Calcular")

    if calcular:
        dados_cliente = pd.DataFrame([cliente])[base.columns]
        probabilidade = modelo.predict_proba(dados_cliente)[0, 1]

        classe = classificar(probabilidade, limiar)
        if classe == "mau pagador":
            st.error(f"Classe prevista: {classe}")
        else:
            st.success(f"Classe prevista: {classe}")
        st.write(f"Probabilidade de ser mau pagador: **{probabilidade:.0%}**")
        st.caption(f"O modelo classifica como mau pagador quando essa probabilidade é {limiar:.0%} ou mais. "
                   "O motivo está na aba Sobre o modelo.")

with aba_modelo:
    st.subheader("Modelo")
    st.write(f"{metricas['modelo']} com limiar de decisão de {str(limiar).replace('.', ',')}.")
    st.write("Aprovar um mau pagador custa mais que recusar um bom. A descrição do dataset usa custo 5 para o "
             "primeiro erro e 1 para o segundo, então o limiar foi escolhido para diminuir esse custo, e não "
             "para ter a maior acurácia.")

    st.subheader("Métricas no teste (200 clientes)")
    nomes = {"acuracia": "Acurácia", "precisao": "Precisão", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
    tabela = pd.DataFrame({
        f"Limiar {str(limiar).replace('.', ',')}": metricas["teste"],
        "Limiar 0,5": metricas["teste_limiar_05"],
    }).rename(index=nomes)
    st.table(tabela.map(formatar))
    st.write(f"Custo no teste: **{metricas['custo']}** com o limiar escolhido e "
             f"**{metricas['custo_limiar_05']}** com o limiar de 0,5.")

    st.subheader("Variáveis mais importantes")
    st.image("modelo/importancia.png")

    st.caption("Projeto de estudo. A base é pequena (1000 clientes), antiga e de outro país, e pode ter vieses "
               "em atributos como idade e sexo. O modelo não deve ser usado para decidir crédito de verdade.")
