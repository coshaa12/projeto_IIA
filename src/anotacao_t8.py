"""Amostra de anotação do T8 (partidos e candidatos por notícia, D032), às cegas.

Só usa notícias do dev (coluna `a` == "dev"): o teste não é tocado.
Gera em data/extracao/:
  desenvolvimento.csv           30 notícias para escrever as regras (lidas pelo assistente; NÃO entram na avaliação)
  anotacao_t8_<nome>.csv        ficheiro a preencher por cada pessoa (25 individuais + 10 comuns, misturadas)
  anotacao_t8_chave.csv         chave (id, url, tipo, jornal, subgrupo, anotador); não anotar nem abrir antes de acabar

Desenho (ver docs/decisoes.md, D039): 22 notícias por tipo de eleição (5 tipos = 110), 20 individuais (5 por pessoa)
+ 2 comuns por tipo; dentro de cada tipo, jornais alternados para não ficar dominado por um só; sem filtro de tamanho
do texto (as curtas ficam, declara-se). Semente 42.

Uso:
    python -m src.anotacao_t8
"""

import argparse
from pathlib import Path

import pandas as pd

SEMENTE = 42
ANOTADORES = ["david", "diogo", "goncalo", "joao"]
TIPOS = ["autarquicas", "europeias", "legislativas", "presidenciais", "regionais"]
N_DESENV = 30
POR_TIPO_INDIV = 5   # por pessoa e por tipo
POR_TIPO_COMUM = 2   # comuns a todos, por tipo
MAX_PALAVRAS = 1200
A_PREENCHER = ["partidos", "candidatos", "notas"]


def alternar_jornais(sub, n, semente):
    """n notícias de `sub`, alternando jornais (round-robin sobre jornais baralhados)."""
    sub = sub.sample(frac=1, random_state=semente)
    filas = {j: list(g.index) for j, g in sub.groupby("fonte")}
    ordem, escolhidas = sorted(filas), []
    while len(escolhidas) < n and any(filas.values()):
        for j in ordem:
            if filas[j] and len(escolhidas) < n:
                escolhidas.append(filas[j].pop(0))
    return sub.loc[escolhidas]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/extracao"))
    args = ap.parse_args()
    args.pasta.mkdir(parents=True, exist_ok=True)
    destinos = [args.pasta / f"anotacao_t8_{n}.csv" for n in ANOTADORES]
    for f in destinos:
        if f.exists() and pd.read_csv(f, keep_default_na=False)["partidos"].astype(str).str.strip().ne("").any():
            raise SystemExit(f"{f} já tem linhas preenchidas: não reescrevo nada.")

    df = pd.read_csv(args.split)
    dev = df[(df["a"] == "dev") & (~df["duplicado"]) & df["tipo"].notna() & df["para_classificacao"]].copy()
    texto = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]]
    dev = dev.merge(texto, on="url", how="left").reset_index(drop=True)
    dev["n_palavras"] = dev["texto"].fillna("").str.split().map(len)

    # 1) desenvolvimento: ao acaso, 6 por tipo (30 no total), fora da avaliação
    desenv = pd.concat([dev[dev["tipo"] == t].sample(n=N_DESENV // len(TIPOS), random_state=SEMENTE) for t in TIPOS])
    desenv[["url", "fonte", "data_pub", "tipo", "titulo", "n_palavras"]].to_csv(args.pasta / "desenvolvimento.csv", index=False)
    resto = dev.drop(index=desenv.index)

    # 2) avaliação: por tipo, 2 comuns + 5 por pessoa
    linhas = []
    for t in TIPOS:
        n = POR_TIPO_COMUM + POR_TIPO_INDIV * len(ANOTADORES)
        sel = alternar_jornais(resto[resto["tipo"] == t], n, SEMENTE).sample(frac=1, random_state=SEMENTE)
        for i, (idx, r) in enumerate(sel.iterrows()):
            if i < POR_TIPO_COMUM:
                linhas.append((idx, "comum", "todos"))
            else:
                linhas.append((idx, "individual", ANOTADORES[(i - POR_TIPO_COMUM) % len(ANOTADORES)]))
    ava = pd.DataFrame(linhas, columns=["idx", "subgrupo", "anotador"]).set_index("idx").join(resto)
    ava = ava.sample(frac=1, random_state=SEMENTE)
    ava["id"] = [f"t8_{i:03d}" for i in range(1, len(ava) + 1)]
    ava["texto_cortado"] = ava["texto"].fillna("").map(lambda s: " ".join(s.split()[:MAX_PALAVRAS]))
    ava["link_arquivo"] = "https://arquivo.pt/wayback/" + ava["tstamp"].astype("int64").astype(str) + "/" + ava["url"]

    ava[["id", "url", "tipo", "fonte", "subgrupo", "anotador", "n_palavras"]].to_csv(
        args.pasta / "anotacao_t8_chave.csv", index=False)
    cols = ["id", "fonte", "data_pub", "titulo", "texto_cortado", "link_arquivo"]
    for nome, f in zip(ANOTADORES, destinos):
        parte = ava[(ava["subgrupo"] == "comum") | (ava["anotador"] == nome)].sample(frac=1, random_state=SEMENTE + 1)
        parte[cols].rename(columns={"texto_cortado": "texto"}).assign(**{c: "" for c in A_PREENCHER}).to_csv(f, index=False)

    print(f"avaliação: {len(ava)} notícias distintas ({(ava['subgrupo'] == 'comum').sum()} comuns); "
          f"desenvolvimento: {len(desenv)}")
    print(pd.crosstab(ava["tipo"], ava["fonte"], margins=True).to_string())
    print("palavras: mediana", int(ava["n_palavras"].median()), "| < 60 palavras:", int((ava["n_palavras"] < 60).sum()),
          "| > %d (cortadas):" % MAX_PALAVRAS, int((ava["n_palavras"] > MAX_PALAVRAS).sum()))
    print("por pessoa:", {n: int(((ava["subgrupo"] == "comum") | (ava["anotador"] == n)).sum()) for n in ANOTADORES})


if __name__ == "__main__":
    main()
