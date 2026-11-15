"""Classificador contra rótulos humanos no grupo C da revisão manual (D025/D034), com as previsões fora da dobra.

O grupo C são 180 notícias do dev do esquema A (a == "dev"), anotadas às cegas. Compara, nas que os anotadores puseram
no âmbito, o tipo do filtro (que é o rótulo de treino) e o tipo previsto pelo melhor modelo na validação cruzada
(TF-IDF uni+bigramas, SVM linear, C=3, texto normal; data/classificacao/cv_oof.pkl). Não treina nada; o teste não é
lido. Dois cenários: só a primeira opinião (verdade.csv) e respostas finais (opiniao_final.csv, D034).

Saída: data/avaliacao_filtro_final/modelo_vs_humanos.md e .csv.

Uso:
    python -m src.modelo_vs_humanos
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from src.classificar import CLASSES

Z = 1.959964
MODELO = "TF-IDF 2-gramas|normal|SVM linear|C=3.0"


def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    m = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - m, c + m


def main():
    pasta = Path("data/avaliacao_filtro")
    saida = Path("data/avaliacao_filtro_final")
    saida.mkdir(exist_ok=True)
    v = pd.read_csv(pasta / "verdade.csv", keep_default_na=False)
    c = v[v["grupo"] == "C_corpus_classificacao"].copy()
    fin = pd.read_csv(pasta / "opiniao_final.csv", keep_default_na=False).set_index("id")["final"]

    y = pd.read_csv("data/classificacao/cv_dev_y.csv")
    idx, prev = pd.read_pickle("data/classificacao/cv_oof.pkl")[MODELO]
    p = np.empty(len(y), dtype=object)
    p[idx] = prev
    pred = pd.Series(p, index=y["url"])
    falta = set(c["url"]) - set(pred.index)
    if falta:
        raise SystemExit(f"{len(falta)} notícias do grupo C sem previsão fora da dobra (não estão no dev?)")
    c["modelo"] = c["url"].map(pred)

    finais = c.copy()
    for i, r in fin.items():
        m = finais["id"] == i
        if m.any():
            finais.loc[m, "real_ambito"] = "n" if r == "n" else "s"
            finais.loc[m, "real_tipo"] = "" if r == "n" else r.split(":", 1)[1]

    linhas, md = [], ["# Classificador contra rótulos humanos (grupo C, dev do esquema A, previsões fora da dobra)", "",
                      f"Modelo: {MODELO}. Só as notícias que os anotadores puseram no âmbito.", "",
                      "| cenário | n no âmbito | filtro certo | IC95 | modelo certo | IC95 | F1-macro filtro | F1-macro modelo | divergem | humanos com o filtro | com o modelo | com nenhum | p (McNemar exato) |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nome, d in [("primeira opinião", c), ("respostas finais", finais)]:
        a = d[d["real_ambito"] == "s"]
        n = len(a)
        kf = int((a["filtro_tipo"] == a["real_tipo"]).sum())
        km = int((a["modelo"] == a["real_tipo"]).sum())
        div = a[a["filtro_tipo"] != a["modelo"]]
        cf = int((div["filtro_tipo"] == div["real_tipo"]).sum())
        cm = int((div["modelo"] == div["real_tipo"]).sum())
        pv = binomtest(cf, cf + cm, 0.5).pvalue if cf + cm else float("nan")
        f1f = f1_score(a["real_tipo"], a["filtro_tipo"], labels=CLASSES, average="macro", zero_division=0)
        f1m = f1_score(a["real_tipo"], a["modelo"], labels=CLASSES, average="macro", zero_division=0)
        (lf, hf), (lm, hm) = wilson(kf, n), wilson(km, n)
        linhas.append({"cenario": nome, "n": n, "filtro_certo": kf, "modelo_certo": km, "f1_filtro": round(f1f, 3),
                       "f1_modelo": round(f1m, 3), "divergem": len(div), "humanos_filtro": cf, "humanos_modelo": cm,
                       "nenhum": len(div) - cf - cm, "p_mcnemar": round(pv, 3)})
        md.append(f"| {nome} | {n} | {kf} ({kf / n:.3f}) | {lf:.3f}-{hf:.3f} | {km} ({km / n:.3f}) | {lm:.3f}-{hm:.3f} | "
                  f"{f1f:.3f} | {f1m:.3f} | {len(div)} | {cf} | {cm} | {len(div) - cf - cm} | {pv:.3f} |")
    pd.DataFrame(linhas).to_csv(saida / "modelo_vs_humanos.csv", index=False)
    (saida / "modelo_vs_humanos.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
