# Risco de crédito

[![Testes](https://github.com/caioishii/risco-credito/actions/workflows/testes.yml/badge.svg)](https://github.com/caioishii/risco-credito/actions/workflows/testes.yml)

Modelo de machine learning que classifica clientes como bom ou mau pagador, usando o dataset German Credit. O projeto tem dois notebooks (exploração e comparação de modelos) e um app em Streamlit para simular um cliente.

App publicado: https://risco-credito-caioishii.streamlit.app

O app dorme quando fica um tempo sem visitas. Se isso acontecer, clique no botão para acordar e espere cerca de um minuto.

No teste com 200 clientes, o modelo encontrou 53 dos 60 maus pagadores.
Baixar o limiar de decisão de 0,50 para 0,15 reduziu o custo dos erros de 156 para 111, mas o modelo passou a recusar mais bons pagadores.

![App com a previsão de um cliente](imagens/app.png)

## Problema

Um banco quer saber, antes de aprovar um empréstimo, se o cliente tem chance de não pagar. Os dois erros possíveis não custam o mesmo: aprovar um mau pagador faz o banco perder o dinheiro emprestado, enquanto recusar um bom pagador só faz perder o lucro daquele cliente. Por isso, além das métricas comuns, o modelo foi avaliado pelo custo dos erros.

## Dados

Statlog (German Credit Data), de Hans Hofmann, disponível no UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (DOI 10.24432/C5NC77). Licença: CC BY 4.0.

São 1000 clientes, 20 atributos e a classe (700 bons e 300 maus pagadores). No arquivo original as colunas categóricas vêm em códigos (A11, A12...). O `data/dicionario.csv` traz o significado de cada código, tirado da descrição do dataset.

- `data/german.data`: arquivo original, sem cabeçalho.
- `data/converter.py`: adiciona os nomes das colunas e gera `data/german.csv`.
- `dados.py`: função que lê o CSV e troca os códigos pelos significados.

## Como rodar

Precisa de Python 3.11 ou mais novo.

```
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Notebooks:

```
jupyter notebook
```

App:

```
streamlit run app.py
```

Testes:

```
pytest
```

Eles conferem o carregamento dos dados, a probabilidade devolvida pelo modelo salvo e a decisão pelo limiar. O GitHub Actions roda os testes a cada push.

O app usa o modelo já salvo em `modelo/`. Para treinar de novo, basta rodar o `notebooks/02_modelos.ipynb` do início ao fim.

## Proteção contra senhas no Git

O repositório tem um script em `.githooks/pre-commit` que roda antes de cada commit. Ele cancela o commit se encontrar um arquivo `.env` ou algum texto com cara de senha ou chave de API. Para ativar depois de clonar:

```
git config core.hooksPath .githooks
```

## O que foi feito

1. **Exploração** (`01_exploracao.ipynb`): tamanho da base, tipos, nulos, balanceamento e relação das colunas com o alvo. O status da conta corrente e a poupança foram as colunas que mais separaram bons e maus pagadores.
2. **Preparação**: divisão de 80% para treino e 20% para teste, com `stratify`. `StandardScaler` nas colunas numéricas e `OneHotEncoder` nas categóricas, dentro de um `ColumnTransformer` e de um `Pipeline`.
3. **Modelos** (`02_modelos.ipynb`): regressão logística, árvore de decisão (profundidade máxima 4) e random forest, com validação cruzada de 5 partes no treino e avaliação final no teste.
4. **Limiar de decisão**: usei a matriz de custo do dataset (aprovar um mau pagador custa 5 e recusar um bom custa 1). O limiar de cada modelo foi escolhido pelo menor custo nas previsões da validação cruzada, sem usar o teste.
5. **App** (`app.py`): formulário com os campos principais e resultado com a classe prevista e a probabilidade. Uma segunda aba mostra as métricas e o gráfico de importância das variáveis.

## Resultados

Métricas no teste (200 clientes, 60 maus pagadores). O mau pagador é a classe positiva, então precisão e recall se referem a ele. O custo é 5 × maus pagadores aprovados + 1 × bons pagadores recusados.

| Modelo | Limiar | Acurácia | Precisão | Recall | F1 | ROC-AUC | Custo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Regressão logística | 0,50 | 0,780 | 0,667 | 0,533 | 0,593 | 0,804 | 156 |
| Regressão logística | 0,15 | 0,585 | 0,411 | 0,883 | 0,561 | 0,804 | 111 |
| Árvore de decisão | 0,50 | 0,660 | 0,439 | 0,483 | 0,460 | 0,684 | 192 |
| Árvore de decisão | 0,15 | 0,600 | 0,412 | 0,783 | 0,540 | 0,684 | 132 |
| Random forest | 0,50 | 0,775 | 0,703 | 0,433 | 0,536 | 0,790 | 181 |
| Random forest | 0,20 | 0,570 | 0,404 | 0,917 | 0,561 | 0,790 | 106 |

ROC-AUC na validação cruzada (treino): regressão logística 0,771, árvore de decisão 0,702 e random forest 0,791.

O modelo escolhido foi a **regressão logística com limiar de 0,15**. Ela e a random forest ficaram praticamente empatadas (com 200 clientes no teste, a diferença de 5 no custo equivale a um mau pagador a mais aprovado). Escolhi a regressão logística por ser mais simples, gerar um arquivo menor e permitir ler o efeito de cada variável pelos coeficientes. Com esse limiar ela encontra 53 dos 60 maus pagadores do teste, mas recusa muitos bons pagadores (acurácia de 0,585).

![Matriz de confusão no teste, com limiar de 0,15](imagens/matriz_confusao.png)

O gráfico é gerado pelo `matriz_confusao.py`, a partir do modelo salvo.

As variáveis que mais aumentam a chance de mau pagador são crédito para educação, não ter propriedade conhecida, saldo negativo na conta e poupança de menos de 100 DM. As que mais diminuem são não ter conta corrente, histórico "conta crítica ou créditos em outros bancos" e crédito para carro usado.

## Limitações

- A base é pequena (1000 clientes) e o teste tem só 200, então as métricas podem mudar bastante com outra divisão.
- Os dados são antigos (o dataset é de 1994) e de outro país (Alemanha), com valores em marcos alemães.
- A base tem atributos como idade, sexo e estado civil e ser trabalhador estrangeiro. O modelo pode repetir vieses desses dados, e alguns desses atributos nem poderiam ser usados numa decisão de crédito real.
- Alguns resultados são difíceis de explicar, como o histórico "nenhum crédito ou todos pagos em dia" ter mais maus pagadores, e várias categorias têm poucos clientes.
- A matriz de custo é a que vem com o dataset, não um custo real de banco.
- É um projeto de estudo: o modelo não serve para decidir crédito de verdade.

## Próximos passos

- Testar outros modelos, como gradient boosting, e ajustar hiperparâmetros com validação cruzada.
- Repetir a divisão treino e teste com outras sementes para ver quanto as métricas variam.
- Analisar se o modelo erra mais para algum grupo (idade, sexo) e testar o modelo sem esses atributos.
