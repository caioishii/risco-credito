# Risco de crédito

Projeto em andamento: modelo que classifica clientes como bom ou mau pagador usando o dataset German Credit.

## Dados

Statlog (German Credit Data), de Hans Hofmann, disponível no UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (DOI 10.24432/C5NC77).
Licença: CC BY 4.0.

O arquivo original `data/german.data` não tem cabeçalho. O script `data/converter.py` adiciona os nomes das colunas e gera `data/german.csv`.

## Como rodar

```
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python data/converter.py
```
