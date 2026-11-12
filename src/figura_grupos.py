"""Figura do T7: fração de cada grupo por jornal, com IC95 de Wilson.

Uso: python -m src.figura_grupos   (lê data/agrupamento_limpo/ic_fonte_kmeans_emb_mascara_8.csv)
Grava relatorio/figuras/grupos_jornal.pdf. Estilo igual ao de src/caracterizar.py.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.caracterizar import COR, COR_AJUSTE, LARGURA, NOMES_JORNAL, TINTA_2

# Nomes dos grupos (k-médias, embeddings, máscara, texto limpo; D038). Por rever pelo grupo.
NOMES = {2: "Presidenciais e figuras", 7: "Política partidária", 4: "Candidaturas locais",
         1: "Voto e lei eleitoral", 3: "Programas e medidas", 5: "Sondagens", 0: "Debates e meios",
         6: "Europeias e UE"}


def main():
    t = pd.read_csv("data/agrupamento_limpo/ic_fonte_kmeans_emb_mascara_8.csv")
    n_tot = t[t.grupo == 0]["n"].sum()
    media = t.groupby("grupo")["k"].sum() / n_tot
    ordem = [2, 7, 4, 1, 3, 5, 0, 6]
    fig, eixos = plt.subplots(2, 4, figsize=(LARGURA, 3.2), sharex=True)
    for ax, g in zip(eixos.ravel(), ordem):
        s = t[t.grupo == g].set_index("valor").loc[list(NOMES_JORNAL)]
        x = range(len(s))
        ax.errorbar(x, s["frac"] * 100, yerr=[(s["frac"] - s["lo"]) * 100, (s["hi"] - s["frac"]) * 100],
                    fmt="o", ms=3, lw=1, color=COR, capsize=1.5)
        ax.axhline(media[g] * 100, color=COR_AJUSTE, lw=0.8, ls="--")
        ax.set_title(NOMES[g], fontsize=7)
        ax.set_xticks(list(x))
        ax.set_xticklabels([NOMES_JORNAL[v] for v in s.index], rotation=60, ha="right", fontsize=6)
        ax.set_ylim(0, None)
        ax.tick_params(axis="y", labelsize=6)
    for ax in eixos[:, 0]:
        ax.set_ylabel("% das notícias", fontsize=7)
    fig.text(0.5, -0.02, "Barras: IC95 de Wilson. Tracejado: fração no corpus todo.", ha="center",
             fontsize=6.5, color=TINTA_2)
    fig.tight_layout()
    fig.savefig("relatorio/figuras/grupos_jornal.pdf")
    print("feito")


if __name__ == "__main__":
    main()
