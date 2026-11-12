"""Intervalos de confiança das frações de cada grupo (T7), por jornal e por ano.

Uso: python -m src.ic_grupos [--atribuicao CSV] [--pasta PASTA] [--nome NOME]

Para cada jornal (e cada ano) e cada grupo:
  - fração com IC95 de Wilson (trata as notícias como independentes);
  - diferença "jornal menos restantes" com IC95 por bootstrap em blocos de mês
    (as notícias do mesmo mês partilham acontecimentos, logo não são independentes).
Só lê as atribuições já calculadas; não altera nada.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEMENTE = 42
N_BOOT = 2000
Z = 1.959964


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    m = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (c - m, c + m)


def tabela_wilson(df, eixo, grupos):
    linhas = []
    for valor, sub in df.groupby(eixo):
        n = len(sub)
        for g in grupos:
            k = int((sub["grupo"] == g).sum())
            lo, hi = wilson(k, n)
            linhas.append(dict(eixo=eixo, valor=valor, grupo=g, n=n, k=k,
                               frac=k / n, lo=lo, hi=hi))
    return pd.DataFrame(linhas)


def bootstrap_diferenca(df, eixo, grupos, rng):
    """Diferença (valor menos restantes) com IC95 por bootstrap em blocos de mês."""
    df = df.assign(mes=df["data_pub"].astype(str).str[:7])
    meses = np.array(sorted(df["mes"].unique()))
    # contagens por (mes, valor, grupo) e por (mes, valor)
    cont = df.groupby(["mes", eixo, "grupo"]).size().unstack(["grupo"], fill_value=0)
    cont = cont.reindex(columns=grupos, fill_value=0)
    valores = sorted(df[eixo].unique())
    idx = pd.MultiIndex.from_product([meses, valores], names=["mes", eixo])
    cont = cont.reindex(idx, fill_value=0)
    arr = cont.to_numpy().reshape(len(meses), len(valores), len(grupos))
    obs = arr.sum(axis=0)  # valores x grupos

    def difs(a):
        por_valor = a.sum(axis=0)
        tot_valor = por_valor.sum(axis=1, keepdims=True)
        tot_grupo = por_valor.sum(axis=0, keepdims=True)
        tot = por_valor.sum()
        resto_k = tot_grupo - por_valor
        resto_n = tot - tot_valor
        with np.errstate(divide="ignore", invalid="ignore"):
            return por_valor / tot_valor - resto_k / resto_n

    d_obs = difs(arr)
    boots = np.empty((N_BOOT,) + d_obs.shape)
    for b in range(N_BOOT):
        sel = rng.integers(0, len(meses), len(meses))
        boots[b] = difs(arr[sel])
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    linhas = []
    for i, v in enumerate(valores):
        for j, g in enumerate(grupos):
            linhas.append(dict(eixo=eixo, valor=v, grupo=g, dif=d_obs[i, j],
                               dif_lo=lo[i, j], dif_hi=hi[i, j],
                               sig=bool(lo[i, j] > 0 or hi[i, j] < 0)))
    return pd.DataFrame(linhas)


def md(t, titulo):
    s = [f"### {titulo}", ""]
    for valor, sub in t.groupby("valor"):
        s.append(f"**{valor}** (n={int(sub['n'].iloc[0])})")
        s.append("")
        s.append("| grupo | fração | IC95 Wilson | dif. vs restantes | IC95 bootstrap (meses) | difere? |")
        s.append("|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            s.append(f"| {r['grupo']} | {r['frac']*100:.1f}% | {r['lo']*100:.1f}-{r['hi']*100:.1f} | "
                     f"{r['dif']*100:+.1f} | {r['dif_lo']*100:+.1f} a {r['dif_hi']*100:+.1f} | "
                     f"{'sim' if r['sig'] else 'não'} |")
        s.append("")
    return "\n".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atribuicao", default="data/agrupamento_limpo/atribuicao_kmeans_emb_mascara_8.csv")
    ap.add_argument("--pasta", default="data/agrupamento_limpo")
    ap.add_argument("--nome", default="kmeans_emb_mascara_8")
    a = ap.parse_args()
    df = pd.read_csv(a.atribuicao)
    sem_data = int(df["data_pub"].isna().sum())
    if sem_data:
        print(f"aviso: {sem_data} notícia(s) sem data excluída(s) destas tabelas")
        df = df.dropna(subset=["data_pub"])
    df["ano"] = df["data_pub"].astype(str).str[:4]
    grupos = sorted(df["grupo"].unique())
    rng = np.random.default_rng(SEMENTE)
    partes = []
    for eixo in ("fonte", "ano"):
        w = tabela_wilson(df, eixo, grupos)
        b = bootstrap_diferenca(df, eixo, grupos, rng)
        t = w.merge(b, on=["eixo", "valor", "grupo"])
        t.to_csv(Path(a.pasta) / f"ic_{eixo}_{a.nome}.csv", index=False)
        partes.append(md(t, f"Por {eixo} ({a.nome})"))
    (Path(a.pasta) / f"ic_{a.nome}.md").write_text(
        f"# IC das frações dos grupos ({a.nome})\n\nSemente {SEMENTE}, {N_BOOT} réplicas, blocos de mês.\n\n"
        + "\n\n".join(partes), encoding="utf-8")
    print("feito")


if __name__ == "__main__":
    main()
