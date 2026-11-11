"""Deteção de "lixo de página" (rodapés, avisos de subscrição, paywall) repetido nos textos das notícias.

Só **mede**: não altera noticias.jsonl nem nenhum resultado já obtido (corpus congelado, D031).

Critério (por jornal): uma linha do corpo do texto (>= MIN_CAR caracteres, depois de tirar espaços) é lixo de página se
  (1) aparece em pelo menos MIN_ARTIGOS notícias do mesmo jornal e
  (2) em pelo menos MIN_ANOS anos diferentes.
Porquê estes dois testes: um rodapé repete-se ao longo dos anos; um texto de agência ou um comunicado que várias
notícias copiam ("As eleições autárquicas realizam-se a 1 de outubro.") repete-se, mas num só período. A condição (2)
evita apagar conteúdo real repetido.

Saídas em data/limpeza/: linhas_lixo.csv (jornal, linha, n_artigos, n_anos) e resumo.md.

Uso:
    python -m src.lixo_pagina
"""

import argparse
from pathlib import Path

import pandas as pd

MIN_ARTIGOS = 10   # v2 (D037): v1 usava 20 e 20 e deixava passar variantes de rodapé e linhas curtas ('Gerir notificações')
MIN_ANOS = 3
MIN_CAR = 8


def linhas_lixo(df):
    """DataFrame (jornal, linha, n_artigos, n_anos) com as linhas que cumprem o critério."""
    e = df[["url", "fonte", "ano", "texto"]].assign(linha=df["texto"].str.split("\n")).explode("linha")
    e["linha"] = e["linha"].str.strip()
    e = e[e["linha"].str.len() >= MIN_CAR].drop_duplicates(["url", "linha"])
    g = e.groupby(["fonte", "linha"]).agg(n_artigos=("url", "size"), n_anos=("ano", "nunique")).reset_index()
    g = g[(g["n_artigos"] >= MIN_ARTIGOS) & (g["n_anos"] >= MIN_ANOS)]
    return g.rename(columns={"fonte": "jornal"}).sort_values(["jornal", "n_artigos"], ascending=[True, False])


def gerar(conj, args):
    """Escreve data/limpeza/texto_limpo.jsonl (url, texto) para as notícias sem cópias (com ou sem tipo): o texto
    sem as linhas de lixo, tudo o resto igual (mesma ordem, mesmas quebras de linha). Não toca em noticias.jsonl."""
    s = pd.read_csv(args.split, keep_default_na=False, low_memory=False, usecols=["url", "fonte", "duplicado"])
    s = s[s["duplicado"].astype(str) != "True"]
    t = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    d = s.merge(t, on="url", how="left")
    d["texto"] = d["texto"].fillna("")
    novos, tirados = [], 0
    for j, x in zip(d["fonte"], d["texto"]):
        ls = x.split("\n")
        manter = [l for l in ls if (j, l.strip()) not in conj]
        tirados += len(ls) - len(manter)
        novos.append("\n".join(manter))
    d["texto_original_car"] = d["texto"].str.len()
    d["texto"] = novos
    d[["url", "texto"]].to_json(args.saida / "texto_limpo.jsonl", orient="records", lines=True, force_ascii=False)
    alt = d["texto"].str.len() != d["texto_original_car"]
    print(f"texto_limpo.jsonl: {len(d)} notícias, {int(alt.sum())} alteradas, {tirados} linhas retiradas, "
          f"{int((d['texto_original_car'] - d['texto'].str.len()).sum()):,} caracteres")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gerar", action="store_true", help="escrever também data/limpeza/texto_limpo.jsonl")
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--saida", type=Path, default=Path("data/limpeza"))
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(args.split, keep_default_na=False, low_memory=False,
                    usecols=["url", "fonte", "data_pub", "para_classificacao", "duplicado"])
    s = s[(s["para_classificacao"].astype(str) == "True") & (s["duplicado"].astype(str) != "True")]
    t = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    df = s.merge(t, on="url").dropna(subset=["texto"]).reset_index(drop=True)
    df["ano"] = df["data_pub"].astype(str).str[:4]

    lixo = linhas_lixo(df)
    lixo.to_csv(args.saida / "linhas_lixo.csv", index=False)

    # por notícia: quantas linhas de lixo tem e que fração dos caracteres representam
    conj = {(j, l) for j, l in zip(lixo["jornal"], lixo["linha"])}
    if args.gerar:
        gerar(conj, args)
    tem, frac = [], []
    for j, x in zip(df["fonte"], df["texto"]):
        ls = [l.strip() for l in x.split("\n")]
        k = [len(l) for l in ls if (j, l) in conj]
        tem.append(len(k))
        frac.append(sum(k) / max(1, len(x)))
    df["n_linhas_lixo"], df["frac_lixo"] = tem, frac

    r = df.groupby("fonte").agg(noticias=("url", "size"), com_lixo=("n_linhas_lixo", lambda v: int((v > 0).sum())),
                                 mediana_frac_nas_com_lixo=("frac_lixo", lambda v: float(v[v > 0].median()) if (v > 0).any() else 0.0))
    r["%_com_lixo"] = (100 * r["com_lixo"] / r["noticias"]).round(1)
    r["linhas_distintas"] = lixo.groupby("jornal").size().reindex(r.index).fillna(0).astype(int)
    r["mediana_frac_nas_com_lixo"] = (100 * r["mediana_frac_nas_com_lixo"]).round(1)
    tot = int((df["n_linhas_lixo"] > 0).sum())
    linhas = ["| Jornal | Notícias | Com lixo | % | Linhas distintas | Mediana % de caracteres (nas com lixo) |", "|---|---|---|---|---|---|"]
    for j, x in r.iterrows():
        linhas.append(f"| {j} | {int(x['noticias'])} | {int(x['com_lixo'])} | {x['%_com_lixo']} | {int(x['linhas_distintas'])} | {x['mediana_frac_nas_com_lixo']} |")
    linhas.append(f"| **Total** | {len(df)} | {tot} | {100 * tot / len(df):.1f} | {len(lixo)} | |")
    (args.saida / "resumo.md").write_text(f"Critério: linha >= {MIN_CAR} car. em >= {MIN_ARTIGOS} notícias do jornal e >= {MIN_ANOS} anos.\n\n" + "\n".join(linhas) + "\n")
    print("\n".join(linhas))
    print("\nLinhas mais frequentes por jornal:")
    for j, g in lixo.groupby("jornal"):
        for _, x in g.head(3).iterrows():
            print(f"  {j:10} {x['n_artigos']:5} art, {x['n_anos']} anos: {x['linha'][:90]}")
    # tipo do rótulo nas notícias com lixo (o lixo é independente do tipo?)
    tp = pd.read_csv(args.split, keep_default_na=False, low_memory=False, usecols=["url", "tipo"])
    d = df.merge(tp, on="url")
    print("\n% de notícias com lixo, por tipo:", (d.groupby("tipo")["n_linhas_lixo"].apply(lambda v: round(100 * (v > 0).mean(), 1))).to_dict())
    print("% de notícias com lixo, por ano:", (d.groupby("ano")["n_linhas_lixo"].apply(lambda v: round(100 * (v > 0).mean(), 1))).to_dict())


if __name__ == "__main__":
    main()
