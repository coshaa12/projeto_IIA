"""T6 (D043): desempenho no "subconjunto difícil", com as previsões fora da dobra já guardadas (só o dev do esquema A).

A D018 definia o subconjunto difícil como as notícias cujo título não menciona o tipo de eleição. A auditoria de
2026-11-14 mostrou que esse é o subconjunto fácil: o rótulo vem então do corpo, que o classificador vê. A D043 redefine-o
como as notícias cujo CORPO não contém nenhuma das expressões que o filtro usa para atribuir o rótulo (padrões TIPOS de
src/filtro.py): aí o rótulo vem só do título, que o classificador não vê. O script reporta os dois.

Não treina nada: lê as previsões fora da dobra (cv_oof.pkl) da validação cruzada de src/classificar.py, para o melhor
modelo (TF-IDF uni+bigramas, SVM linear, C=3,0), sem máscara (data/classificacao/) e com a máscara D040
(data/classificacao_d040/). O teste não é lido (carregar_dev só devolve a == "dev").

Saídas em data/subconjunto_dificil/: resultado.csv, resultado.md.

Uso:
    python -m src.subconjunto_dificil
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.classificar import CLASSES
from src.filtro import TIPOS
from src.pesquisa import sem_acentos
from src.preprocessar import carregar_dev

Z = 1.959964
SEMENTE = 42
N_BOOT = 2000
MODELO = "TF-IDF 2-gramas|{}|SVM linear|C=3.0"
FONTES = {"normal": Path("data/classificacao"), "mascara": Path("data/classificacao_d040")}


def tem_tipo(texto):
    s = sem_acentos(texto or "")
    return any(p.search(s) for p in TIPOS.values())


def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    m = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - m, c + m


def previsoes(pasta, variante, urls):
    y = pd.read_csv(pasta / "cv_dev_y.csv")
    if not (y["url"].to_numpy() == urls).all():
        raise SystemExit(f"{pasta}/cv_dev_y.csv não está na mesma ordem do dev")
    idx, prev = pd.read_pickle(pasta / "cv_oof.pkl")[MODELO.format(variante)]
    out = np.empty(len(urls), dtype=object)
    out[idx] = prev
    return out


def medir(nome, variante, m, y, p, rng):
    n = int(m.sum())
    k = int((p[m] == y[m]).sum())
    lo, hi = wilson(k, n)
    f1 = f1_score(y[m], p[m], labels=CLASSES, average="macro", zero_division=0)
    ii = np.flatnonzero(m)
    bs = [f1_score(y[j], p[j], labels=CLASSES, average="macro", zero_division=0)
          for j in (rng.choice(ii, len(ii)) for _ in range(N_BOOT))]
    return {"subconjunto": nome, "variante": variante, "n": n, "fracao_dev": round(n / len(m), 4),
            "exatidao": round(k / n, 4), "exatidao_ic95_lo": round(lo, 4), "exatidao_ic95_hi": round(hi, 4),
            "f1_macro": round(f1, 4), "f1_ic95_lo": round(float(np.percentile(bs, 2.5)), 4),
            "f1_ic95_hi": round(float(np.percentile(bs, 97.5)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--pasta", type=Path, default=Path("data/subconjunto_dificil"))
    args = ap.parse_args()
    args.pasta.mkdir(parents=True, exist_ok=True)

    dev = carregar_dev(args.recolha, args.split)
    tit = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "titulo"]].drop_duplicates("url")
    dev = dev.merge(tit, on="url", how="left")
    y = dev["tipo"].to_numpy()
    corpo = dev["texto"].map(tem_tipo).to_numpy()
    titulo = dev["titulo"].map(tem_tipo).to_numpy()
    subs = {"todas": np.ones(len(dev), bool),
            "corpo sem expressão de tipo (D043)": ~corpo, "corpo com expressão de tipo": corpo,
            "título sem expressão de tipo (D018)": ~titulo, "título com expressão de tipo": titulo}

    rng = np.random.default_rng(SEMENTE)
    linhas = []
    for variante, pasta in FONTES.items():
        p = previsoes(pasta, variante, dev["url"].to_numpy())
        linhas += [medir(nome, variante, m, y, p, rng) for nome, m in subs.items()]
    r = pd.DataFrame(linhas)
    r.to_csv(args.pasta / "resultado.csv", index=False)

    cruz = pd.crosstab(pd.Series(titulo, name="título com tipo"), pd.Series(corpo, name="corpo com tipo"))
    tipos_sub = pd.Series(y[~corpo]).value_counts()
    md = ["# Subconjunto difícil (D043): melhor modelo, previsões fora da dobra no dev do esquema A", "",
          f"Dev: {len(dev)} notícias. Modelo: {MODELO.format('<variante>')}. IC95: Wilson (exatidão) e bootstrap de "
          f"notícias, {N_BOOT} réplicas, semente {SEMENTE} (F1-macro).", "",
          "| subconjunto | variante | n | fração do dev | exatidão | IC95 | F1-macro | IC95 |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {x.subconjunto} | {x.variante} | {x.n} | {x.fracao_dev:.3f} | {x.exatidao:.3f} | {x.exatidao_ic95_lo:.3f}-{x.exatidao_ic95_hi:.3f} | "
           f"{x.f1_macro:.3f} | {x.f1_ic95_lo:.3f}-{x.f1_ic95_hi:.3f} |" for x in r.itertuples()]
    md += ["", "Cruzamento título × corpo (expressões de tipo do filtro):", "", "```", cruz.to_string(), "```", "",
           "Tipo (rótulo do filtro) no subconjunto \"corpo sem expressão de tipo\": "
           + ", ".join(f"{t} {n}" for t, n in tipos_sub.items()) + "."]
    (args.pasta / "resultado.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
