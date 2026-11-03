"""Fase 0: sondagem da viabilidade do corpus no Arquivo.pt.

Para cada jornal, ano e termo, faz uma pesquisa (por omissão 1 página de 500
resultados), deduplica por URL e classifica cada URL com src/fontes.py.
Não é a recolha final: serve para decidir fontes, secções e estratégia.

Uso:
    python -m src.sondagem                 # sondagem completa (~30-35 min)
    python -m src.sondagem --anos 2019     # teste rápido
    python -m src.sondagem --so-amostras   # só refaz amostras.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.arquivo import pesquisar, texto_extraido
from src.fontes import FONTES, analisar_url, normalizar_url

TERMOS = ["eleições", "legislativas", "presidenciais", "autárquicas", "europeias", "regionais"]
ANOS = list(range(2015, 2026))
SEMENTE = 42


def recolher(args):
    """Pesquisas na API; guarda estimativas.csv e resultados.csv e devolve os resultados."""
    linhas, estimativas = [], []
    for fonte in args.fontes:
        for ano in args.anos:
            for termo in TERMOS:
                itens, n_est = pesquisar(termo, FONTES[fonte], ano, ano, args.max_paginas)
                estimativas.append({"fonte": fonte, "ano_recolha": ano, "termo": termo,
                                    "n_estimado": n_est, "n_devolvidos": len(itens)})
                for it in itens:
                    e_noticia, seccao, data_pub = analisar_url(fonte, it["originalURL"])
                    linhas.append({
                        "fonte": fonte,
                        "termo": termo,
                        "ano_recolha": ano,
                        "tstamp": it["tstamp"],
                        "url": it["originalURL"],
                        "url_norm": normalizar_url(it["originalURL"]),
                        "titulo": it.get("title", ""),
                        "e_noticia": e_noticia,
                        "seccao_url": seccao,
                        "data_pub_url": data_pub,
                        "link_texto": it.get("linkToExtractedText", ""),
                    })
            n = sum(e["n_devolvidos"] for e in estimativas[-len(TERMOS):])
            print(f"{fonte} {ano}: {n} resultados", flush=True)

    df = pd.DataFrame(linhas)
    pd.DataFrame(estimativas).to_csv(args.saida / "estimativas.csv", index=False)

    # Mesmo URL encontrado por vários termos/anos: fica a recolha mais antiga
    df = df.sort_values("tstamp")
    termos = df.groupby(["fonte", "url_norm"])["termo"].agg(lambda t: "|".join(sorted(set(t))))
    df = df.drop_duplicates(["fonte", "url_norm"]).drop(columns="termo")
    df = df.join(termos.rename("termos"), on=["fonte", "url_norm"])
    df.to_csv(args.saida / "resultados.csv", index=False)
    return df


def amostrar(df, n, saida):
    """Guarda n textos extraídos por jornal (amostras.json) para avaliar o ruído.

    Algumas páginas não têm texto extraído no Arquivo.pt (404): são saltadas e contadas.
    """
    amostras, sem_texto = [], 0
    for fonte, grupo in df[df["e_noticia"]].groupby("fonte"):
        obtidas = 0
        for _, r in grupo.sample(frac=1, random_state=SEMENTE).iterrows():
            if obtidas == n:
                break
            texto = texto_extraido(r["link_texto"])
            if texto is None:
                sem_texto += 1
                continue
            amostras.append({"fonte": fonte, "url": r["url"], "texto": texto})
            obtidas += 1
    (saida / "amostras.json").write_text(json.dumps(amostras, ensure_ascii=False, indent=1))
    print(f"Amostras: {len(amostras)} textos; {sem_texto} páginas sem texto extraído (404)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anos", type=int, nargs="+", default=ANOS)
    ap.add_argument("--fontes", nargs="+", default=list(FONTES), choices=list(FONTES))
    ap.add_argument("--max-paginas", type=int, default=1)
    ap.add_argument("--amostras", type=int, default=3, help="textos extraídos por jornal")
    ap.add_argument("--so-amostras", action="store_true",
                    help="não pesquisa; reaproveita resultados.csv e só obtém as amostras")
    ap.add_argument("--saida", type=Path, default=Path("data/sondagem"))
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    if args.so_amostras:
        df = pd.read_csv(args.saida / "resultados.csv")
    else:
        df = recolher(args)
    amostrar(df, args.amostras, args.saida)

    resumo = df.groupby("fonte").agg(urls=("url_norm", "size"), noticias=("e_noticia", "sum"))
    print(resumo.to_string())
    print(f"Guardado em {args.saida}/")


if __name__ == "__main__":
    main()
