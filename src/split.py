"""Fase 3: deduplicação e conjuntos de avaliação (D021, D022, D024).

Lê data/recolha/corpus.csv (src/filtro.py) e data/recolha/noticias.jsonl e grava
data/split/split.csv, com uma linha por notícia no âmbito. Colunas novas:

  duplicado   cópia da mesma fonte com similaridade >= LIMIAR_COPIA: sai do corpus (D022)
  grupo       identificador do grupo de quase-duplicados (similaridade >= LIMIAR_GRUPO, entre jornais
              também): um grupo nunca se divide entre treino e teste
  episodio    data da eleição do tipo mais próxima da data da notícia (a <= 400 dias), ou vazio
  rank_ep     0 = eleição mais recente do tipo, 1 = a anterior, ...
  a           "dev" ou "teste": 20% de teste, estratificado por tipo×ano (A, D021)
  c           "teste" = eleição mais recente de cada tipo (C, ronda 1); "treino"; "fora" = treino
              retirado por partilhar grupo com o teste (D022)
  d_<fonte>   o mesmo para o jornal de fora (D, D024): "teste" = esse jornal

As colunas a, c e d_* só têm valor nas notícias para a classificação (não duplicadas). A, C e D são
três avaliações distintas e independentes: nunca se misturam numa mesma tabela de resultados.
Os hiperparâmetros escolhem-se por validação cruzada no "dev" de A; C e D corrêm-se no fim, com os
hiperparâmetros já fixos, e usam todas as notícias de classificação não duplicadas.

Uso:
    python -m src.split
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

SEMENTE = 42
LIMIAR_COPIA = 0.95  # mesma fonte: é a mesma notícia com outro URL
LIMIAR_GRUPO = 0.8  # qualquer fonte: não separar entre treino e teste
FRACAO_TESTE = 0.2
DIAS_MAXIMOS = 400  # distância máxima entre a notícia e a eleição a que se atribui

# Datas das eleições em Portugal (2015-2024). A CONFIRMAR pelo grupo contra a Comissão Nacional de
# Eleições / SGMAI (eleicoes.mai.gov.pt). Regionais: Madeira (2015, 2019, 2023, 2024 antecipadas) e
# Açores (2016, 2020, 2024). A Madeira 2024 faltava na 1.ª versão; foi detetada pelo pico de maio de 2024
# na figura de cobertura mensal (src/caracterizar.py).
ELEICOES = {
    "legislativas": ["2015-10-04", "2019-10-06", "2022-01-30", "2024-03-10"],
    "presidenciais": ["2016-01-24", "2021-01-24"],
    "autarquicas": ["2017-10-01", "2021-09-26"],
    "europeias": ["2019-05-26", "2024-06-09"],
    "regionais": ["2015-03-29", "2016-10-16", "2019-09-22", "2020-10-25", "2023-09-24", "2024-02-04",
                  "2024-05-26"],
}


def similaridades(textos, limiar):
    """Pares (i < j) com similaridade do cosseno (TF-IDF do texto) >= limiar."""
    X = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True).fit_transform(textos)
    linhas, colunas, valores = [], [], []
    for i in range(0, X.shape[0], 1000):
        M = (X[i:i + 1000] @ X.T).tocoo()
        m = (M.data >= limiar) & (M.row + i < M.col)
        linhas += list(M.row[m] + i)
        colunas += list(M.col[m])
        valores += list(M.data[m])
    return pd.DataFrame({"a": linhas, "b": colunas, "s": valores})


def episodio(tipo, data):
    """(data da eleição mais próxima do mesmo tipo, 0 = a mais recente), ou (None, None)."""
    if pd.isna(data):
        return None, None
    datas = [pd.Timestamp(d) for d in ELEICOES[tipo]]
    k = min(range(len(datas)), key=lambda i: abs((data - datas[i]).days))
    if abs((data - datas[k]).days) > DIAS_MAXIMOS:
        return None, None
    return ELEICOES[tipo][k], len(datas) - 1 - k


def marcar_treino(df, teste, nome):
    """Coluna `nome`: teste / treino / fora. "fora" = notícia de treino no mesmo grupo de uma de teste."""
    grupos_teste = set(df.loc[teste, "grupo"])
    col = pd.Series(np.nan, index=df.index, dtype=object)
    cls = df["para_classificacao"]
    col[cls] = "treino"
    col[cls & df["grupo"].isin(grupos_teste)] = "fora"
    col[cls & teste] = "teste"
    df[nome] = col


def construir(pasta):
    corpus = pd.read_csv(pasta / "corpus.csv")
    texto = pd.read_json(pasta / "noticias.jsonl", lines=True)[["url", "texto"]]
    df = corpus[corpus["exclusao"].isna()].merge(texto, on="url", how="left")
    df = df.sort_values(["data_pub", "url"]).reset_index(drop=True)  # ordem fixa: mantém-se a mais antiga
    df["para_classificacao"] = df["para_classificacao"].astype(bool)
    print(f"No âmbito: {len(df)} | para a classificação: {df['para_classificacao'].sum()}")

    # 1. cópias da mesma fonte e grupos de quase-duplicados, sobre o corpus inteiro no âmbito
    E = similaridades(df["texto"].fillna(""), LIMIAR_GRUPO)
    E["mesma_fonte"] = df["fonte"].values[E["a"]] == df["fonte"].values[E["b"]]
    copias = E[E["mesma_fonte"] & (E["s"] >= LIMIAR_COPIA)]
    n = len(df)
    _, comp = connected_components(sp.coo_matrix((np.ones(len(copias)), (copias["a"], copias["b"])), shape=(n, n)),
                                   directed=False)
    df["duplicado"] = df.groupby(comp).cumcount() > 0  # em cada componente fica só a primeira (a mais antiga)
    manter = ~df["duplicado"].values
    E = E[manter[E["a"]] & manter[E["b"]]]
    _, grupo = connected_components(sp.coo_matrix((np.ones(len(E)), (E["a"], E["b"])), shape=(n, n)), directed=False)
    df["grupo"] = grupo
    print(f"Cópias da mesma fonte (>= {LIMIAR_COPIA}): {df['duplicado'].sum()} removidas")
    df["para_classificacao"] &= ~df["duplicado"]
    print(f"Para a classificação, sem cópias: {df['para_classificacao'].sum()}")

    # 2. eleição a que cada notícia pertence (só para C)
    data = pd.to_datetime(df["data_pub"], errors="coerce")
    ep = [episodio(t, d) for t, d in zip(df["tipo"], data)]
    df["episodio"] = [e[0] for e in ep]
    df["rank_ep"] = [e[1] for e in ep]

    # 3. A: 20% de teste, estratificado por tipo×ano, grupos inteiros
    cls = df["para_classificacao"]
    base = df[cls]
    estrato = base["tipo"] + "_" + base["data_pub"].fillna("0000").str[:4]
    k = round(1 / FRACAO_TESTE)
    raros = estrato.map(estrato.value_counts()) < k  # estratos com menos de k notícias (ex.: sem data)
    comum = estrato[~raros].groupby(base.loc[~raros, "tipo"]).agg(lambda s: s.mode()[0])  # passam ao do seu tipo
    estrato[raros] = base.loc[raros, "tipo"].map(comum)
    dobras = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEMENTE)
    _, idx_teste = next(dobras.split(base, estrato, base["grupo"]))
    df["a"] = pd.Series(np.nan, index=df.index, dtype=object)
    df.loc[base.index, "a"] = "dev"
    df.loc[base.index[idx_teste], "a"] = "teste"

    # 4. C (ronda 1): a eleição mais recente de cada tipo fica de fora
    marcar_treino(df, cls & (df["rank_ep"] == 0), "c")

    # 5. D: um jornal de fora de cada vez
    for fonte in sorted(df["fonte"].unique()):
        marcar_treino(df, cls & (df["fonte"] == fonte), f"d_{fonte}")
    return df


def resumo(df):
    cls = df[df["para_classificacao"]]
    print("\nA: dev/teste por tipo")
    print(pd.crosstab(cls["tipo"], cls["a"], margins=True).to_string())
    print("\nC (ronda 1): por tipo")
    print(pd.crosstab(cls["tipo"], cls["c"], margins=True).to_string())
    print("\nC: eleições de teste")
    print(cls[cls["c"] == "teste"].groupby(["tipo", "episodio"]).size().to_string())
    print("\nD: jornal de fora (linhas = jornal em teste, colunas = tipo)")
    d = [c for c in df.columns if c.startswith("d_")]
    print(pd.DataFrame({c[2:]: cls.loc[cls[c] == "teste", "tipo"].value_counts() for c in d}).T.to_string())
    print("\nD: notícias de treino retiradas por partilharem grupo com o teste")
    print({c[2:]: int((cls[c] == "fora").sum()) for c in d})
    print(f"\nSem episódio (ficam sempre no treino de C): {int(cls['episodio'].isna().sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=Path("data/recolha"))
    ap.add_argument("--saida", type=Path, default=Path("data/split"))
    args = ap.parse_args()

    df = construir(args.pasta)
    args.saida.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["texto"]).to_csv(args.saida / "split.csv", index=False)
    resumo(df)


if __name__ == "__main__":
    main()
