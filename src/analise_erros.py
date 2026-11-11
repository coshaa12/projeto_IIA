"""Análise de falhas (T9) do melhor modelo, só nas previsões fora do fold do dev (o teste não é aberto).

Modelo: TF-IDF uni+bigramas + SVM linear (C=3), texto normal; compara com a variante com máscara.
Gera, em data/analise_erros/:
  confusao_<variante>.csv   matriz de confusão (linhas = rótulo do filtro, colunas = previsão)
  erros_svm_normal.csv      todos os erros (url, real, previsto, jornal, data, título, contagens de palavras-chave)
  estatisticas.md           estatísticas automáticas sobre todos os erros
  amostra_lida.csv          amostra estratificada por par (real, previsto) para leitura manual; a coluna
                            `categoria` é preenchida à mão (não é reescrita se já tiver categorias)

O "real" é o rótulo do filtro (palavras-chave), não uma anotação humana: parte dos erros são rótulos errados.

Uso:
    python -m src.analise_erros
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.filtro import TIPOS
from src.pesquisa import sem_acentos

CLASSES = ["autarquicas", "europeias", "legislativas", "presidenciais", "regionais"]
CHAVE = {"normal": "TF-IDF 2-gramas|normal|SVM linear|C=3.0", "mascara": "TF-IDF 2-gramas|mascara|SVM linear|C=3.0"}
N_AMOSTRA = 48
SEMENTE = 42


def contagens(texto):
    s = sem_acentos(texto)
    return {t: len(p.findall(s)) for t, p in TIPOS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=Path("data/classificacao"))
    ap.add_argument("--saida", type=Path, default=Path("data/analise_erros"))
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    oof = pd.read_pickle(args.pasta / "cv_oof.pkl")
    y = pd.read_csv(args.pasta / "cv_dev_y.csv")
    for v, k in CHAVE.items():
        idx, prev = oof[k]
        real = y["y"].to_numpy()[idx]
        cm = pd.DataFrame(confusion_matrix(real, prev, labels=CLASSES), index=CLASSES, columns=CLASSES)
        cm.to_csv(args.saida / f"confusao_{v}.csv")
        print(f"{v}: {int((real != prev).sum())} erros em {len(real)}\n{cm}\n")

    idx, prev = oof[CHAVE["normal"]]
    e = pd.DataFrame({"url": y["url"].to_numpy()[idx], "real": y["y"].to_numpy()[idx], "previsto": prev})
    e = e[e["real"] != e["previsto"]]
    s = pd.read_csv(args.split, keep_default_na=False, low_memory=False, usecols=["url", "fonte", "data_pub", "titulo"])
    t = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    e = e.merge(s, on="url", how="left").merge(t, on="url", how="left")
    c = pd.DataFrame(list(e["texto"].map(contagens)), index=e.index)
    e["n_car"] = e["texto"].str.len()
    e["ano"] = e["data_pub"].astype(str).str[:4]
    e["real_no_corpo"] = [int(c.loc[i, r]) for i, r in zip(e.index, e["real"])]
    e["prev_no_corpo"] = [int(c.loc[i, p]) for i, p in zip(e.index, e["previsto"])]
    e["nenhuma_no_corpo"] = c.sum(axis=1).eq(0)
    e.drop(columns="texto").join(c.add_prefix("n_")).to_csv(args.saida / "erros_svm_normal.csv", index=False)

    # estatísticas automáticas
    n = len(e)
    tot = pd.read_csv(args.pasta / "cv_dev_y.csv")["url"].to_frame().merge(s, on="url")
    L = [f"Erros do melhor modelo no dev (CV): {n} em {len(y)} ({n / len(y):.1%}).\n",
         "| Indicador (sobre os erros) | n | % |", "|---|---|---|",
         f"| palavra do tipo do rótulo ausente do corpo (só estava no título) | {(e['real_no_corpo'] == 0).sum()} | {(e['real_no_corpo'] == 0).mean():.0%} |",
         f"| nenhuma palavra de nenhum tipo no corpo | {e['nenhuma_no_corpo'].sum()} | {e['nenhuma_no_corpo'].mean():.0%} |",
         f"| o tipo previsto tem mais palavras no corpo do que o rótulo | {(e['prev_no_corpo'] > e['real_no_corpo']).sum()} | {(e['prev_no_corpo'] > e['real_no_corpo']).mean():.0%} |",
         f"| rótulo com uma só ocorrência no corpo | {(e['real_no_corpo'] == 1).sum()} | {(e['real_no_corpo'] == 1).mean():.0%} |",
         f"| corpo com menos de 800 caracteres | {(e['n_car'] < 800).sum()} | {(e['n_car'] < 800).mean():.0%} |",
         f"| a mediana de caracteres: erros {int(e['n_car'].median())}, dev {int(pd.read_json(args.recolha / 'noticias.jsonl', lines=True)['texto'].str.len().median())} (corpus todo) | | |",
         "", "Taxa de erro por jornal e por ano (erros / notícias do dev):", "",
         "| Jornal | erros | dev | taxa |", "|---|---|---|---|"]
    por = e["fonte"].value_counts()
    for j, d in tot["fonte"].value_counts().items():
        L.append(f"| {j} | {por.get(j, 0)} | {d} | {por.get(j, 0) / d:.1%} |")
    L += ["", "| Ano | erros | dev | taxa |", "|---|---|---|---|"]
    tot["ano"] = tot["data_pub"].astype(str).str[:4]
    pa = e["ano"].value_counts()
    for a, d in sorted(tot["ano"].value_counts().items()):
        L.append(f"| {a} | {pa.get(a, 0)} | {d} | {pa.get(a, 0) / d:.1%} |")
    (args.saida / "estatisticas.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # amostra para leitura (não reescrever se já tem categorias)
    f = args.saida / "amostra_lida.csv"
    if f.exists() and pd.read_csv(f, keep_default_na=False)["categoria"].astype(str).str.strip().ne("").any():
        print(f"\n{f} já tem categorias: não reescrevo.")
        return
    partes = [g.sample(min(len(g), max(1, round(len(g) / n * N_AMOSTRA))), random_state=SEMENTE) for _, g in e.groupby(["real", "previsto"])]
    a = pd.concat(partes)
    a[["url", "real", "previsto", "fonte", "data_pub", "titulo", "n_car", "real_no_corpo", "prev_no_corpo"]].assign(categoria="", nota="").to_csv(f, index=False)
    print(f"\n{len(a)} erros na amostra, em {f}")


if __name__ == "__main__":
    main()
