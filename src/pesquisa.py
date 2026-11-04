"""Fase 2, passo 1: encontrar as notícias candidatas no Arquivo.pt (D019).

Para cada jornal, ano de recolha e termo, pagina a pesquisa por ordem de
relevância até a API deixar de devolver resultados ou até uma página ter
menos de LIMIAR_PARAGEM das notícias a passar o pré-filtro. Exclui formatos
sem texto, secções internacionais e de desporto e, quando o URL tem data, notícias fora de
2015-2024, deduplica por URL e marca quais passam o
pré-filtro. As rejeitadas ficam no ficheiro: servem para estimar a revocação.

Cada pesquisa fica em cache (data/recolha/pesquisa/), por isso o script pode
ser interrompido e retomado. Se PRE_FILTRO ou LIMIAR_PARAGEM mudarem, a cache
tem de ser apagada (a regra de paragem depende deles).

Uso:
    python -m src.pesquisa                 # todos os anos de recolha
    python -m src.pesquisa --anos 2019     # teste rápido
"""

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd

from src.arquivo import paginas
from src.fontes import DOMINIOS_ANTIGOS, FONTES, analisar_url, motivo_exclusao, normalizar_url
from src.sondagem import TERMOS

ANOS_RECOLHA = list(range(2015, 2026))  # 2025 apanha notícias de 2024 arquivadas mais tarde (D012)
PERIODO = (2015, 2024)  # anos de publicação (D012)
LIMIAR_PARAGEM = 0.10

# Vocabulário eleitoral genérico (D019), aplicado ao título e ao URL sem acentos.
# Não se limita aos tipos de eleição, para não selecionar o corpus pelo rótulo (D018).
PRE_FILTRO = re.compile(
    r"elei[c\ufffd]|eleitor|\bvot[oa]|\bvotos\b|campanha|candidat|sondage|\burnas?\b"
    r"|absten|debate|\bcne\b|boletins? de voto|escrut[i\ufffd]nio|mandato"
    r"|legislativ|aut[a\ufffd]rquic|presidenciais|presidencial|europeias|regionais"
)


def sem_acentos(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    # Títulos antigos (ex.: JN 2015) vêm com a codificação estragada: "elei\ufffd\ufffdes"
    return re.sub("\ufffd+", "\ufffd", texto)


def passa_pre_filtro(titulo, url):
    return bool(PRE_FILTRO.search(sem_acentos(f"{titulo} {url}")))


def _ficheiro_cache(pasta, site, ano, termo):
    return pasta / f"{site}_{ano}_{sem_acentos(termo)}.json"


def pesquisar_termo(fonte, site, ano, termo):
    """Pagina uma pesquisa com a regra de paragem. Devolve (linhas, log_paginas)."""
    linhas, log = [], []
    for n, (itens, n_est) in enumerate(paginas(termo, site, ano, ano)):
        noticias = passam = 0
        for it in itens:
            url = it["originalURL"]
            e_noticia, seccao, data_pub = analisar_url(fonte, url)
            if not e_noticia:
                continue
            noticias += 1
            motivo = motivo_exclusao(url, seccao)
            if motivo is None and data_pub and not PERIODO[0] <= int(data_pub[:4]) <= PERIODO[1]:
                motivo = "fora_periodo"  # só quando o URL tem a data (Público, Expresso, Observador)
            pre = motivo is None and passa_pre_filtro(it.get("title", ""), url)
            passam += pre
            linhas.append({
                "fonte": fonte, "termo": termo, "ano_recolha": ano, "pagina": n,
                "tstamp": it["tstamp"], "url": url, "url_norm": normalizar_url(url),
                "titulo": it.get("title", ""), "seccao_url": seccao,
                "data_pub_url": data_pub, "exclusao": motivo, "pre_filtro": pre,
            })
        fracao = passam / noticias if noticias else 0
        log.append({"fonte": fonte, "site": site, "ano_recolha": ano, "termo": termo, "pagina": n,
                    "n_estimado": n_est, "itens": len(itens), "noticias": noticias,
                    "passam": passam, "fracao": round(fracao, 3)})
        if fracao < LIMIAR_PARAGEM:
            break
    return linhas, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anos", type=int, nargs="+", default=ANOS_RECOLHA)
    ap.add_argument("--fontes", nargs="+", default=list(FONTES), choices=list(FONTES))
    ap.add_argument("--saida", type=Path, default=Path("data/recolha"))
    args = ap.parse_args()
    cache = args.saida / "pesquisa"
    cache.mkdir(parents=True, exist_ok=True)

    inicio = time.time()
    linhas, log = [], []
    for fonte in args.fontes:
        for ano in args.anos:
            for site in [FONTES[fonte]] + DOMINIOS_ANTIGOS.get(fonte, []):
                for termo in TERMOS:
                    f = _ficheiro_cache(cache, site, ano, termo)
                    if f.exists():
                        dados = json.loads(f.read_text())
                    else:
                        l, p = pesquisar_termo(fonte, site, ano, termo)
                        dados = {"linhas": l, "paginas": p}
                        f.write_text(json.dumps(dados, ensure_ascii=False))
                    linhas.extend(dados["linhas"])
                    log.extend(dados["paginas"])
            n = sum(p["noticias"] for p in log if p["fonte"] == fonte and p["ano_recolha"] == ano)
            print(f"{fonte} {ano}: {n} notícias ({time.time() - inicio:.0f} s)", flush=True)

    pd.DataFrame(log).to_csv(args.saida / "paginas.csv", index=False)

    # Mesmo URL encontrado por vários termos/anos: fica a recolha mais antiga
    df = pd.DataFrame(linhas).sort_values("tstamp")
    termos = df.groupby(["fonte", "url_norm"])["termo"].agg(lambda t: "|".join(sorted(set(t))))
    df = df.drop_duplicates(["fonte", "url_norm"]).drop(columns=["termo", "pagina"])
    df = df.join(termos.rename("termos"), on=["fonte", "url_norm"])
    df.to_csv(args.saida / "candidatos.csv", index=False)

    resumo = df.groupby("fonte").agg(
        noticias=("url_norm", "size"),
        internacional=("exclusao", lambda s: (s == "internacional").sum()),
        desporto=("exclusao", lambda s: (s == "desporto").sum()),
        sem_texto=("exclusao", lambda s: (s == "sem_texto").sum()),
        fora_periodo=("exclusao", lambda s: (s == "fora_periodo").sum()),
        pre_filtro=("pre_filtro", "sum"),
    )
    print(resumo.to_string())
    print(f"Pedidos: {len(log)}; tempo: {time.time() - inicio:.0f} s; guardado em {args.saida}/")


if __name__ == "__main__":
    main()
