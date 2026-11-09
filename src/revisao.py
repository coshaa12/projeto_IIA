"""Ficheiro para a revisão manual do âmbito e do rótulo (D019, D022, D024).

Grava data/recolha/revisao.csv com três grupos, misturados ao acaso:
  A  todas as notícias com texto da amostra de rejeitadas pelo pré-filtro (data/recolha/rejeitadas.jsonl):
     medem a revocação do pré-filtro, por jornal
  B  N_POR_JORNAL notícias "sem_tipo" do filtro (data/recolha/corpus.csv): medem a revocação do filtro
  C  N_POR_JORNAL notícias da classificação, só do "dev" de A (data/split/split.csv), para o teste
     continuar intocado: medem a precisão do âmbito e do rótulo

revisao.csv é a chave (grupo, rótulo do filtro, anotador) e não se anota. Cada pessoa anota o seu
revisao_<nome>.csv, às cegas (sem grupo, tipo nem exclusão): N_COMUM notícias comuns aos quatro, para a
concordância entre anotadores, e o resto repartido de forma estratificada por grupo×jornal, para o
efeito do anotador não se confundir com o do grupo ou do jornal. Preenche-se `no_ambito_real(s/n)`,
`tipo_real` (regionais, legislativas, presidenciais, autarquicas, europeias ou vazio) e `notas`.

Uso:
    python -m src.revisao
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEMENTE = 42
N_POR_JORNAL = 30
CARACTERES_TEXTO = 400
COLUNAS = ["grupo", "fonte", "data_pub", "titulo", "inicio_texto", "url", "link_arquivo", "exclusao", "tipo"]
A_PREENCHER = ["no_ambito_real(s/n)", "tipo_real", "notas"]
COLUNAS_CEGAS = ["id", "fonte", "data_pub", "titulo", "inicio_texto", "link_arquivo"]
ANOTADORES = ["david", "diogo", "goncalo", "joao"]
COMUM = "todos"
N_COMUM = 40  # anotadas pelos quatro: concordância entre anotadores


def por_jornal(df, n):
    return df.groupby("fonte").sample(n=n, random_state=SEMENTE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    args = ap.parse_args()

    destino = args.recolha / "revisao.csv"
    for f in [destino] + [args.recolha / f"revisao_{n}.csv" for n in ANOTADORES]:
        if f.exists():
            antigo = pd.read_csv(f)
            cols = [c for c in A_PREENCHER[:2] if c in antigo.columns]
            preenchidas = antigo[cols].notna().any(axis=1).sum() if cols else 0
            if preenchidas:
                raise SystemExit(f"{f} já tem {preenchidas} linhas preenchidas: não reescrevo nada.")

    texto = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]]

    a = pd.read_json(args.recolha / "rejeitadas.jsonl", lines=True)
    a = a[a["estado"] == "ok"].assign(grupo="A_rejeitada_pre_filtro", exclusao="rejeitada_pre_filtro", tipo=None)

    corpus = pd.read_csv(args.recolha / "corpus.csv")
    b = por_jornal(corpus[corpus["exclusao"] == "sem_tipo"], N_POR_JORNAL).assign(grupo="B_sem_tipo")

    split = pd.read_csv(args.split)
    dev = split[split["para_classificacao"] & (split["a"] == "dev")]
    c = por_jornal(dev, N_POR_JORNAL).assign(grupo="C_corpus_classificacao")

    bc = pd.concat([b, c]).merge(texto, on="url", how="left")
    df = pd.concat([a, bc], ignore_index=True)
    df["inicio_texto"] = df["texto"].str[:CARACTERES_TEXTO]
    # página tal como o Arquivo.pt a guardou (o site original pode já não existir)
    df["link_arquivo"] = "https://arquivo.pt/wayback/" + df["tstamp"].astype("int64").astype(str) + "/" + df["url"]
    df = df[COLUNAS].sample(frac=1, random_state=SEMENTE).reset_index(drop=True)
    df.insert(0, "id", range(1, len(df) + 1))
    df["anotador"] = dividir(df)
    df.to_csv(destino, index=False)

    # um ficheiro por pessoa, às cegas: sem grupo, tipo nem exclusão (o rótulo do filtro ancora quem anota)
    for nome in ANOTADORES:
        parte = df[df["anotador"].isin([nome, COMUM])].sample(frac=1, random_state=SEMENTE)
        parte = parte[COLUNAS_CEGAS].assign(**{c: "" for c in A_PREENCHER})
        parte.to_csv(args.recolha / f"revisao_{nome}.csv", index=False)

    print(f"{destino}: {len(df)} notícias (chave, não anotar aqui)")
    print(pd.crosstab([df["grupo"], df["fonte"]], df["anotador"], margins=True).to_string())


def dividir(df):
    """Anotador de cada linha: N_COMUM comuns a todos e o resto repartido por estrato grupo×jornal."""
    estrato = df["grupo"] + "_" + df["fonte"]
    comuns, _ = train_test_split(df.index, train_size=N_COMUM, stratify=estrato, random_state=SEMENTE)
    anotador = pd.Series(COMUM, index=df.index)
    resto = df.drop(index=comuns).sample(frac=1, random_state=SEMENTE)
    resto = resto.assign(estrato=estrato[resto.index]).sort_values("estrato", kind="stable")
    # em cada estrato, rotação que continua de um estrato para o seguinte: cargas iguais (±1)
    anotador[resto.index] = [ANOTADORES[i % len(ANOTADORES)] for i in range(len(resto))]
    return anotador


if __name__ == "__main__":
    main()
