"""Fase 0: valida a extração a partir do HTML arquivado (D013) numa amostra.

Para cada jornal e ano de recolha, sorteia notícias de data/sondagem/resultados.csv,
descarrega o HTML arquivado e aplica src/noticia.py. Mede, por jornal, quantas
páginas têm HTML, texto, secção e data, e se a data extraída coincide com a do
URL (Público, Expresso e Observador têm a data no URL).

Uso:
    python -m src.validar_html                 # 3 notícias por jornal e ano (~5 min)
    python -m src.validar_html --por-ano 1     # teste rápido
"""

import argparse
from pathlib import Path

import pandas as pd

from src.arquivo import html_arquivado
from src.noticia import extrair

SEMENTE = 42
MIN_CARACTERES = 300  # abaixo disto o texto é provavelmente um excerto (paywall) ou lixo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-ano", type=int, default=3, help="notícias por jornal e ano de recolha")
    ap.add_argument("--pasta", type=Path, default=Path("data/sondagem"))
    args = ap.parse_args()

    df = pd.read_csv(args.pasta / "resultados.csv")
    noticias = df[df["e_noticia"] & df["ano_recolha"].between(2015, 2024)]
    amostra = (noticias.sample(frac=1, random_state=SEMENTE)
               .groupby(["fonte", "ano_recolha"]).head(args.por_ano)
               .sort_values(["fonte", "ano_recolha"]))

    linhas = []
    for i, r in enumerate(amostra.itertuples(), 1):
        html = html_arquivado(r.tstamp, r.url)
        info = extrair(html) if html else None
        linhas.append({
            "fonte": r.fonte, "ano_recolha": r.ano_recolha, "url": r.url,
            "seccao_url": r.seccao_url, "data_pub_url": r.data_pub_url,
            "tem_html": html is not None,
            "n_caracteres": len(info["texto"]) if info else 0,
            "titulo": info["titulo"] if info else None,
            "seccao_meta": info["seccao_meta"] if info else None,
            "data_pub": info["data_pub"] if info else None,
            "inicio_texto": info["texto"][:300] if info else None,
        })
        if i % 20 == 0:
            print(f"{i}/{len(amostra)}", flush=True)

    v = pd.DataFrame(linhas)
    v.to_csv(args.pasta / "validacao_html.csv", index=False)

    v["texto_ok"] = v["n_caracteres"] >= MIN_CARACTERES
    v["tem_seccao_meta"] = v["seccao_meta"].notna()
    v["tem_data"] = v["data_pub"].notna()
    com_data_url = v.dropna(subset=["data_pub_url", "data_pub"])
    v["data_coincide"] = None
    v.loc[com_data_url.index, "data_coincide"] = com_data_url["data_pub_url"] == com_data_url["data_pub"]

    resumo = v.groupby("fonte").agg(
        n=("url", "size"), html=("tem_html", "mean"), texto_ok=("texto_ok", "mean"),
        caracteres_mediana=("n_caracteres", "median"), seccao_meta=("tem_seccao_meta", "mean"),
        data=("tem_data", "mean"),
        data_coincide_url=("data_coincide", lambda s: s.dropna().astype(bool).mean()),
    ).round(2)
    print(resumo.to_string())
    print(f"Guardado em {args.pasta / 'validacao_html.csv'}")


if __name__ == "__main__":
    main()
