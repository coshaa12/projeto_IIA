"""Caracterização do corpus (T1): estatísticas, lei de Zipf e figuras para o artigo.

Usa o corpus final: notícias no âmbito sem as cópias da mesma fonte (data/split/split.csv, D022),
com o texto de data/recolha/noticias.jsonl. Tokenização simples (sequências de letras e dígitos,
minúsculas), anterior ao pré-processamento de T4, para descrever o texto tal como está.

Saídas:
  data/caracterizacao/estatisticas.json   números gerais
  data/caracterizacao/por_jornal.csv      notícias, comprimento e tipos por jornal
  data/caracterizacao/ano_tipo.csv        notícias por ano e tipo
  relatorio/figuras/cobertura_mensal.pdf  notícias por mês, por tipo, com as datas das eleições
  relatorio/figuras/comprimento.pdf       distribuição do comprimento (palavras) por jornal
  relatorio/figuras/zipf.pdf              frequência vs. ordem (log-log) e ajuste da lei de Zipf

Uso:
    python -m src.caracterizar
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.split import ELEICOES

TOKEN = re.compile(r"\w+")
NOMES_TIPO = {"autarquicas": "Autárquicas", "legislativas": "Legislativas", "presidenciais": "Presidenciais",
              "europeias": "Europeias", "regionais": "Regionais"}
NOMES_JORNAL = {"dn": "DN", "expresso": "Expresso", "jn": "JN", "observador": "Observador",
                "publico": "Público", "rtp": "RTP"}
# Paleta categórica de referência (skill dataviz), validada; aqui só se usa o 1.º tom (uma série por painel)
COR = "#2a78d6"
COR_AJUSTE = "#eb6834"
TINTA, TINTA_2, GRELHA = "#1f1f1e", "#5f5e58", "#e4e3dd"
ZIPF_ORDENS = (10, 10_000)  # intervalo de ordens usado no ajuste (evita a cabeça e a cauda de hapax)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRELHA,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.bbox": "tight",
})
LARGURA = 4.8  # polegadas: largura do texto em LNCS (~12,2 cm)


def carregar(split, recolha):
    df = pd.read_csv(split)
    df = df[~df["duplicado"]]
    texto = pd.read_json(recolha / "noticias.jsonl", lines=True)[["url", "texto"]]
    df = df.merge(texto, on="url", how="left")
    df["data"] = pd.to_datetime(df["data_pub"], errors="coerce")
    df["tokens"] = df["texto"].fillna("").str.lower().map(TOKEN.findall)
    df["n_palavras"] = df["tokens"].map(len)
    return df


def zipf(contagem):
    freq = np.array(sorted(contagem.values(), reverse=True), dtype=float)
    ordem = np.arange(1, len(freq) + 1)
    lo, hi = ZIPF_ORDENS
    m = (ordem >= lo) & (ordem <= min(hi, len(freq)))
    declive, intercecao = np.polyfit(np.log10(ordem[m]), np.log10(freq[m]), 1)
    r2 = np.corrcoef(np.log10(ordem[m]), np.log10(freq[m]))[0, 1] ** 2
    return ordem, freq, -declive, intercecao, r2


def fig_cobertura(df, destino):
    tipos = list(NOMES_TIPO)
    mensal = df.dropna(subset=["data"]).groupby([df["data"].dt.to_period("M"), "tipo"]).size().unstack(fill_value=0)
    mensal = mensal.reindex(pd.period_range("2015-01", "2024-12", freq="M"), fill_value=0)
    x = mensal.index.to_timestamp()
    fig, eixos = plt.subplots(len(tipos), 1, figsize=(LARGURA, 5.6), sharex=True,
                              gridspec_kw={"hspace": 0.55})
    for ax, t in zip(eixos, tipos):
        for d in ELEICOES[t]:
            ax.axvline(pd.Timestamp(d), color=TINTA_2, lw=0.7, ls=(0, (2, 2)), zorder=1)
        ax.plot(x, mensal[t].values, color=COR, lw=1.2, zorder=2)
        ax.set_title(f"{NOMES_TIPO[t]} (n = {int(mensal[t].sum()):,})".replace(",", " "), loc="left", color=TINTA, pad=2)
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
    eixos[len(tipos) // 2].set_ylabel("Notícias por mês")
    eixos[-1].set_xlabel("Data de publicação (tracejado: dia da eleição)")
    fig.align_ylabels()
    fig.savefig(destino)
    plt.close(fig)


def fig_comprimento(df, destino):
    ordem = df.groupby("fonte")["n_palavras"].median().sort_values().index
    dados = [df.loc[df["fonte"] == f, "n_palavras"].clip(lower=1).values for f in ordem]
    fig, ax = plt.subplots(figsize=(LARGURA, 2.4))
    ax.boxplot(dados, vert=False, widths=0.5, whis=(5, 95), showfliers=False, patch_artist=True,
               boxprops=dict(facecolor=COR + "33", edgecolor=COR, lw=1), medianprops=dict(color=COR, lw=2),
               whiskerprops=dict(color=TINTA_2, lw=0.8), capprops=dict(color=TINTA_2, lw=0.8))
    ax.set_yticks(range(1, len(ordem) + 1), [NOMES_JORNAL[f] for f in ordem])
    for i, d in enumerate(dados, start=1):
        ax.text(np.percentile(d, 75), i + 0.32, f"mediana {int(np.median(d))}", fontsize=6.5, color=TINTA_2, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("Palavras por notícia (escala logarítmica; bigodes: percentis 5 e 95)")
    ax.grid(axis="y", visible=False)
    fig.savefig(destino)
    plt.close(fig)


def fig_zipf(ordem, freq, alfa, intercecao, destino):
    fig, ax = plt.subplots(figsize=(LARGURA, 2.8))
    ax.loglog(ordem, freq, color=COR, lw=1.5, label="Corpus")
    lo, hi = ZIPF_ORDENS
    xs = np.array([1, len(freq)], dtype=float)
    ax.loglog(xs, 10 ** intercecao * xs ** (-alfa), color=COR_AJUSTE, lw=1, ls=(0, (4, 2)),
              label=f"Ajuste: f ∝ r^(−{alfa:.2f}) (ordens {lo}–{hi:,})".replace(",", " "))
    ax.set_xlabel("Ordem da palavra (r)")
    ax.set_ylabel("Frequência (f)")
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(destino)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--saida", type=Path, default=Path("data/caracterizacao"))
    ap.add_argument("--figuras", type=Path, default=Path("relatorio/figuras"))
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    args.figuras.mkdir(parents=True, exist_ok=True)

    df = carregar(args.split, args.recolha)
    cls = df[df["para_classificacao"]]
    contagem = Counter(tok for toks in df["tokens"] for tok in toks)
    ordem, freq, alfa, intercecao, r2 = zipf(contagem)
    n_tokens = int(sum(contagem.values()))
    hapax = sum(1 for v in contagem.values() if v == 1)
    top = contagem.most_common(10)

    grupos = df.groupby("grupo")["fonte"].agg(["size", "nunique"])
    est = {
        "noticias_corpus_final": len(df),
        "noticias_classificacao": len(cls),
        "noticias_ambiguas": int((~df["para_classificacao"]).sum()),
        "copias_mesma_fonte_removidas": int(pd.read_csv(args.split)["duplicado"].sum()),
        "noticias_em_grupos_entre_jornais": int(grupos.loc[grupos["nunique"] > 1, "size"].sum()),
        "periodo": [str(df["data"].min().date()), str(df["data"].max().date())],
        "tokens": n_tokens,
        "vocabulario": len(contagem),
        "hapax": hapax,
        "hapax_pct": round(100 * hapax / len(contagem), 1),
        "palavras_por_noticia": {k: round(float(v), 1) for k, v in df["n_palavras"].describe(
            percentiles=[0.05, 0.5, 0.95]).items() if k != "count"},
        "zipf_alfa": round(float(alfa), 3), "zipf_r2": round(float(r2), 4), "zipf_ordens": list(ZIPF_ORDENS),
        "palavras_mais_frequentes": top,
        "classes": cls["tipo"].value_counts().to_dict(),
        "razao_maior_menor_classe": round(cls["tipo"].value_counts().max() / cls["tipo"].value_counts().min(), 1),
    }
    (args.saida / "estatisticas.json").write_text(json.dumps(est, ensure_ascii=False, indent=2))

    por_jornal = df.groupby("fonte").agg(noticias=("url", "size"), mediana_palavras=("n_palavras", "median"),
                                         media_palavras=("n_palavras", "mean"))
    por_jornal = por_jornal.join(pd.crosstab(cls["fonte"], cls["tipo"])).join(
        df.groupby("fonte")["seccao_meta"].apply(lambda s: round(100 * s.notna().mean(), 1)).rename("pct_seccao_meta"))
    por_jornal.round(1).to_csv(args.saida / "por_jornal.csv")
    ano_tipo = pd.crosstab(df["data"].dt.year.astype("Int64").rename("ano"), df["tipo"], margins=True)
    ano_tipo.to_csv(args.saida / "ano_tipo.csv")

    fig_cobertura(df, args.figuras / "cobertura_mensal.pdf")
    fig_comprimento(df, args.figuras / "comprimento.pdf")
    fig_zipf(ordem, freq, alfa, intercecao, args.figuras / "zipf.pdf")

    print(json.dumps(est, ensure_ascii=False, indent=2))
    print(por_jornal.round(1).to_string())
    print(ano_tipo.to_string())


if __name__ == "__main__":
    main()
