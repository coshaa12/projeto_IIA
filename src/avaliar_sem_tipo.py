"""D041 (ideia I1 da auditoria): o classificador fixado, avaliado nas notícias "sem tipo" anotadas à mão.

O grupo B da revisão manual (D025) são 180 notícias que o filtro deixou sem tipo de eleição (nenhuma expressão de
tipo no título nem no corpo). Os anotadores consideraram 86 do âmbito e deram-lhes um tipo. São um teste com rótulo
humano, independente do filtro, em que a regra de palavras-chave não consegue responder por construção.

Protocolo, fixado antes de correr (condições do Gonçalo, D041):
  - modelo: TF-IDF uni+bigramas (pré-processamento E4, D030) + SVM linear, C=3 (D035), texto normal, só o corpo;
  - treinado só no dev do esquema A; o teste de A não é lido;
  - uma única execução, sem qualquer ajuste depois de ver o resultado;
  - resultado exploratório: exatidão com IC95 de Wilson (n = 86), F1-macro e matriz de confusão.
O script recusa correr se alguma das notícias avaliadas estiver em data/split/split.csv (qualquer partição).

Saídas em data/avaliacao_sem_tipo/: resultado.json, resultado.md, previsoes.csv.

Uso:
    python -m src.avaliar_sem_tipo
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

from src.classificar import CLASSES, regra_palavras
from src.preprocessar import carregar_dev, configuracoes, preparar

Z = 1.959964
C_SVM = 3.0


def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    m = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return round(c - m, 3), round(c + m, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--verdade", type=Path, default=Path("data/avaliacao_filtro/verdade.csv"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_sem_tipo"))
    args = ap.parse_args()
    args.pasta.mkdir(parents=True, exist_ok=True)

    v = pd.read_csv(args.verdade, keep_default_na=False)
    b = v[v["grupo"].str.startswith("B") & (v["real_ambito"] == "s")].copy()
    no_split = set(pd.read_csv(args.split, usecols=["url"], low_memory=False)["url"])
    dentro = sorted(set(b["url"]) & no_split)
    if dentro:
        raise SystemExit(f"{len(dentro)} notícias avaliadas estão em split.csv (seria abrir uma partição): {dentro[:3]}")
    textos = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    b = b.merge(textos, on="url", how="left")
    if b["texto"].isna().any():
        raise SystemExit(f"{int(b['texto'].isna().sum())} notícias sem texto em noticias.jsonl")

    dev = carregar_dev(args.recolha, args.split)
    cfg = configuracoes()["E4"][1]
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=3, sublinear_tf=True,
                          ngram_range=(1, 2), max_features=300000)
    X = vec.fit_transform([" ".join(preparar(x, cfg)) for x in dev["texto"]])
    y = dev["tipo"].to_numpy()
    svm = LinearSVC(C=C_SVM).fit(X, y)

    real = b["real_tipo"].to_numpy()
    prev = svm.predict(vec.transform([" ".join(preparar(x, cfg)) for x in b["texto"]]))
    maioritaria = pd.Series(y).value_counts().idxmax()
    regra = regra_palavras(b["texto"])
    n = len(b)

    def linha(nome, p):
        k = int((p == real).sum())
        lo, hi = wilson(k, n)
        return {"modelo": nome, "certas": k, "n": n, "exatidao": round(k / n, 3), "ic95_lo": lo, "ic95_hi": hi,
                "f1_macro_5_classes": round(float(f1_score(real, p, labels=CLASSES, average="macro", zero_division=0)), 3)}

    linhas = [linha(f"TF-IDF uni+bigramas + SVM (C={C_SVM}), treinado no dev de A", prev),
              linha("regra de palavras-chave no corpo (sem sinal: classe maioritária)", regra),
              linha(f"classe maioritária do dev ({maioritaria})", pd.Series([maioritaria] * n).to_numpy())]
    cm = pd.DataFrame(confusion_matrix(real, prev, labels=CLASSES), index=CLASSES, columns=CLASSES)
    por_classe = []
    for c in CLASSES:
        m = real == c
        if m.sum():
            k = int((prev[m] == c).sum())
            lo, hi = wilson(k, int(m.sum()))
            por_classe.append({"classe": c, "n": int(m.sum()), "certas": k, "revocacao": round(k / m.sum(), 3), "ic95_lo": lo, "ic95_hi": hi})
    res = {"n_dev_treino": len(dev), "n_avaliadas": n, "em_split_csv": 0, "resultados": linhas,
           # orient="index": chave exterior = linha (humano). cm.to_dict() indexava pela coluna (modelo), ao contrário do nome.
           "por_classe": por_classe, "confusao_linhas_humano_colunas_modelo": cm.to_dict(orient="index"),
           "distribuicao_humana": pd.Series(real).value_counts().to_dict(),
           "distribuicao_prevista": pd.Series(prev).value_counts().to_dict()}
    (args.pasta / "resultado.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    b.assign(previsto=prev, regra=regra)[["id", "fonte", "data_pub", "titulo", "anotador", "real_tipo", "previsto", "regra"]].to_csv(
        args.pasta / "previsoes.csv", index=False)
    md = ["# Classificador fixado nas notícias \"sem tipo\" anotadas à mão (D041)", "",
          f"Treino: dev do esquema A ({len(dev)} notícias). Avaliação: {n} notícias do grupo B que os anotadores puseram no âmbito; "
          "nenhuma está em split.csv. Exploratório.", "",
          "| modelo | certas | n | exatidão | IC95 Wilson | F1-macro (5 classes) |", "|---|---|---|---|---|---|"]
    md += [f"| {r['modelo']} | {r['certas']} | {r['n']} | {r['exatidao']} | {r['ic95_lo']}-{r['ic95_hi']} | {r['f1_macro_5_classes']} |" for r in linhas]
    md += ["", "Revocação por classe (rótulo humano):", "", "| classe | n | certas | revocação | IC95 Wilson |", "|---|---|---|---|---|"]
    md += [f"| {r['classe']} | {r['n']} | {r['certas']} | {r['revocacao']} | {r['ic95_lo']}-{r['ic95_hi']} |" for r in por_classe]
    md += ["", "Matriz de confusão (linhas = humano, colunas = modelo):", "", "```", cm.to_string(), "```"]
    (args.pasta / "resultado.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
