"""T7: estabilidade do k-médias em poucos valores de k e robustez das diferenças entre jornais ao valor de k (D042).

Não refaz a grelha de src/agrupar.py. Usa as embeddings com máscara e texto limpo e a partição de k=8 já guardada
(data/agrupamento_limpo/atribuicao_kmeans_emb_mascara_8.csv), que primeiro reproduz (tem de dar ARI = 1).

1. Estabilidade, para k em K:
   - entre sementes, com o procedimento da partição final (n_init=10): ARI médio e mínimo entre N_SEMENTES corridas.
     A grelha de src/agrupar.py media-a com n_init=1, o que mede o ruído de uma inicialização e não o do procedimento;
   - entre subamostras de 80% das notícias (o método de Ben-Hur et al.): ARI na interseção de N_PARES pares.
2. Robustez: as diferenças "jornal menos restantes" de cada grupo de k=8 (bootstrap em blocos de mês, como em
   src/ic_grupos.py), com valor de p por bootstrap e correção de Holm; e, para k=5 e k=10, a mesma diferença no grupo
   que mais se sobrepõe (maior índice de Jaccard) ao grupo de k=8.

Saídas em data/agrupamento_limpo/: estabilidade_k.csv, robustez_k.csv, estabilidade_k.md.

Uso:
    python -m src.estabilidade_k
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.figura_grupos import NOMES

SEMENTE = 42
K = [5, 8, 10, 12]
K_ROBUSTEZ = [5, 10]
N_SEMENTES = 6
N_PARES = 8
FRACAO = 0.8
N_BOOT = 20000
PASTA = Path("data/agrupamento_limpo")


def estabilidade(X):
    linhas = []
    rng = np.random.default_rng(SEMENTE)
    for k in K:
        corridas = [KMeans(k, n_init=10, random_state=SEMENTE + 1 + i).fit_predict(X) for i in range(N_SEMENTES)]
        a = [adjusted_rand_score(x, y) for x, y in combinations(corridas, 2)]
        b = []
        for _ in range(N_PARES):
            i1 = rng.choice(len(X), int(FRACAO * len(X)), replace=False)
            i2 = rng.choice(len(X), int(FRACAO * len(X)), replace=False)
            r1 = np.full(len(X), -1)
            r2 = np.full(len(X), -1)
            r1[i1] = KMeans(k, n_init=5, random_state=int(rng.integers(1_000_000))).fit_predict(X[i1])
            r2[i2] = KMeans(k, n_init=5, random_state=int(rng.integers(1_000_000))).fit_predict(X[i2])
            com = (r1 >= 0) & (r2 >= 0)
            b.append(adjusted_rand_score(r1[com], r2[com]))
        linhas.append({"k": k, "ari_sementes_ninit10_media": round(float(np.mean(a)), 3), "ari_sementes_ninit10_min": round(float(np.min(a)), 3),
                       "ari_subamostras80_media": round(float(np.mean(b)), 3), "ari_subamostras80_min": round(float(np.min(b)), 3)})
        print(linhas[-1], flush=True)
    return pd.DataFrame(linhas)


def diferencas(df, rot, rng):
    """Diferença (jornal menos restantes) por grupo, IC95 e valor de p bilateral, por bootstrap em blocos de mês."""
    k = int(rot.max()) + 1
    meses = sorted(df["mes"].unique())
    fontes = sorted(df["fonte"].unique())
    mi = {m: i for i, m in enumerate(meses)}
    fi = {f: i for i, f in enumerate(fontes)}
    c = np.zeros((len(meses), len(fontes), k))
    np.add.at(c, (df["mes"].map(mi).to_numpy(), df["fonte"].map(fi).to_numpy(), rot), 1)

    def dif(c):
        pv = c.sum(axis=0)
        tv = pv.sum(axis=1, keepdims=True)
        tg = pv.sum(axis=0, keepdims=True)
        return pv / tv - (tg - pv) / (pv.sum() - tv)

    bs = np.empty((N_BOOT, len(fontes), k))
    for b in range(N_BOOT):
        bs[b] = dif(c[rng.integers(0, len(meses), len(meses))])
    p = np.clip(2 * np.minimum((bs <= 0).mean(axis=0), (bs >= 0).mean(axis=0)), 1 / N_BOOT, 1)
    return fontes, dif(c), np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0), p


def holm(p):
    """Máscara das hipóteses rejeitadas a 5% com a correção de Holm."""
    ordem = np.argsort(p.ravel())
    rej = np.zeros(p.size, dtype=bool)
    for i, j in enumerate(ordem):
        if p.ravel()[j] <= 0.05 / (p.size - i):
            rej[j] = True
        else:
            break
    return rej.reshape(p.shape)


def main():
    a = pd.read_csv(PASTA / "atribuicao_kmeans_emb_mascara_8.csv")
    urls = pd.read_csv("data/embeddings/urls.csv")["url"]
    pos = pd.Series(np.arange(len(urls)), index=urls)
    X = np.load("data/embeddings/mascara_limpo.npy")[pos[a["url"]].to_numpy()]
    g8 = KMeans(8, n_init=10, random_state=SEMENTE).fit_predict(X)
    ari = adjusted_rand_score(a["grupo"], g8)
    assert ari > 0.999, f"a partição de k=8 não se reproduz (ARI {ari:.3f})"
    g8 = a["grupo"].to_numpy()

    est = estabilidade(X)
    est.to_csv(PASTA / "estabilidade_k.csv", index=False)

    ok = a["data_pub"].notna().to_numpy()  # uma notícia sem data fica fora, como em src/ic_grupos.py
    df = a[ok].assign(mes=a.loc[ok, "data_pub"].astype(str).str[:7]).reset_index(drop=True)
    rng = np.random.default_rng(SEMENTE)
    fontes, d8, lo8, hi8, p8 = diferencas(df, g8[ok], rng)
    h8 = holm(p8)
    t = pd.DataFrame([{"fonte": f, "grupo_k8": g, "nome": NOMES[g], "dif_k8": d8[i, g], "lo_k8": lo8[i, g], "hi_k8": hi8[i, g],
                       "p_k8": p8[i, g], "ic95_sem_zero_k8": bool(lo8[i, g] > 0 or hi8[i, g] < 0), "holm_k8": bool(h8[i, g])}
                      for i, f in enumerate(fontes) for g in range(8)])
    resumo = []
    for k in K_ROBUSTEZ:
        rot = KMeans(k, n_init=10, random_state=SEMENTE).fit_predict(X)
        ct = pd.crosstab(g8, rot)
        par, jac = {}, {}
        for g in range(8):
            j = {h: ct.loc[g, h] / (ct.loc[g].sum() + ct[h].sum() - ct.loc[g, h]) for h in ct.columns}
            par[g] = max(j, key=j.get)
            jac[g] = j[par[g]]
        _, d, lo, hi, _ = diferencas(df, rot[ok], rng)
        fi = {f: i for i, f in enumerate(fontes)}
        t[f"grupo_k{k}"] = t["grupo_k8"].map(par)
        t[f"jaccard_k{k}"] = t["grupo_k8"].map(jac).round(2)
        t[f"dif_k{k}"] = [d[fi[f], par[g]] for f, g in zip(t["fonte"], t["grupo_k8"])]
        t[f"lo_k{k}"] = [lo[fi[f], par[g]] for f, g in zip(t["fonte"], t["grupo_k8"])]
        t[f"hi_k{k}"] = [hi[fi[f], par[g]] for f, g in zip(t["fonte"], t["grupo_k8"])]
        t[f"mantem_k{k}"] = (np.sign(t[f"dif_k{k}"]) == np.sign(t["dif_k8"])) & ((t[f"lo_k{k}"] > 0) | (t[f"hi_k{k}"] < 0))
        resumo.append((k, round(float(adjusted_rand_score(g8, rot)), 3), int(t.loc[t["holm_k8"], f"mantem_k{k}"].sum()),
                       {NOMES[g]: f"grupo {par[g]} (Jaccard {jac[g]:.2f})" for g in range(8)}))
    t.round(4).to_csv(PASTA / "robustez_k.csv", index=False)

    n_h = int(t["holm_k8"].sum())
    md = ["# Estabilidade em poucos k e robustez das diferenças entre jornais (D042)", "",
          f"k-médias sobre embeddings com máscara, texto limpo, {len(a)} notícias. Semente {SEMENTE}.", "",
          "## Estabilidade (ARI)", "",
          f"| k | entre {N_SEMENTES} sementes, n_init=10: média | mínimo | entre subamostras de {int(FRACAO * 100)}% ({N_PARES} pares): média | mínimo |",
          "|---|---|---|---|---|"]
    md += [f"| {r.k} | {r.ari_sementes_ninit10_media} | {r.ari_sementes_ninit10_min} | {r.ari_subamostras80_media} | {r.ari_subamostras80_min} |"
           for r in est.itertuples()]
    md += ["", "## Diferenças jornal menos restantes em k=8", "",
           f"IC95 sem zero: {int(t['ic95_sem_zero_k8'].sum())} de {len(t)}. Rejeitadas com a correção de Holm (5%, {N_BOOT} réplicas): {n_h}.", ""]
    for k, ari_k, mant, corr in resumo:
        md += [f"## k={k} (ARI com a partição de k=8: {ari_k})", "",
               f"Das {n_h} diferenças que resistem a Holm em k=8, mantêm o sinal e o IC95 sem zero no grupo correspondente: **{mant}**.", "",
               "Correspondência dos grupos: " + "; ".join(f"{n} → {c}" for n, c in corr.items()) + ".", ""]
    md += ["## As diferenças que resistem a Holm em k=8 (pontos percentuais)", "",
           "| jornal | grupo (k=8) | k=8 | IC95 | k=5 | IC95 | mantém | k=10 | IC95 | mantém |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t[t["holm_k8"]].itertuples():
        md.append(f"| {r.fonte} | {r.nome} | {100 * r.dif_k8:+.1f} | {100 * r.lo_k8:+.1f} a {100 * r.hi_k8:+.1f} | {100 * r.dif_k5:+.1f} | "
                  f"{100 * r.lo_k5:+.1f} a {100 * r.hi_k5:+.1f} | {'sim' if r.mantem_k5 else 'não'} | {100 * r.dif_k10:+.1f} | "
                  f"{100 * r.lo_k10:+.1f} a {100 * r.hi_k10:+.1f} | {'sim' if r.mantem_k10 else 'não'} |")
    (PASTA / "estabilidade_k.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
