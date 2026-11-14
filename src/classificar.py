"""Classificação do tipo de eleição (T6): baselines e modelos, validação cruzada no dev do esquema A.

Só usa o **dev** do esquema A (o teste e os esquemas C e D só se abrem no fim, com os modelos fixados).
Validação cruzada de 5 folds por grupo de quase-duplicados (D022). Só o corpo do texto, sem o título (D018).

Representações: TF-IDF (pré-processamento E4, D030; unigramas e uni+bigramas), embeddings de frases
(src/embeddings.py) e TF-IDF + embeddings. Variante do texto: "normal" e "mascara" (ablação da D018:
expressões que definem o rótulo substituídas por um marcador neutro).
Modelos: baseline maioritária, baseline de palavras-chave (as expressões do filtro, aplicadas ao corpo),
regressão logística, SVM linear, Naive Bayes complementar (TF-IDF), k vizinhos e gradient boosting (embeddings).

Para cada combinação (e hiperparâmetro): F1-macro (média e desvio entre folds; F1 agregado das previsões fora do fold com IC95 por
bootstrap), exatidão, F1 por classe e tempos de treino e de previsão (custo, T10).

Saídas em data/classificacao/: cv_resultados.csv, cv_resultados.md, cv_oof_<id>.csv (previsões fora do fold).

Uso:
    python -m src.classificar [--rapido]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from src.filtro import TIPOS
from src.pesquisa import sem_acentos
from src.preprocessar import BASE, carregar_dev, configuracoes, preparar

CLASSES = ["autarquicas", "europeias", "legislativas", "presidenciais", "regionais"]
N_FOLDS = 5
N_BOOT = 1000
SEMENTE = 42


def texto_pre(df, variante):
    """TF-IDF: tokens de `preparar` (E4, ou E8 para a máscara) juntos por espaços."""
    cfg = configuracoes()["E4" if variante == "normal" else "E8"][1]
    return [" ".join(preparar(x, cfg)) for x in df["texto"]]


def regra_palavras(textos):
    """Baseline de palavras-chave: o tipo com mais ocorrências das expressões do filtro no corpo do texto."""
    prev = []
    for x in textos:
        s = sem_acentos(x)
        c = {t: len(p.findall(s)) for t, p in TIPOS.items()}
        prev.append(max(c, key=c.get) if max(c.values()) else "legislativas")  # sem sinal: classe maioritária
    return np.array(prev)


def modelos(rapido):
    """(representacao_base, nome, hiperparametro, construtor). base: 'tfidf', 'emb' ou 'ambos'."""
    m = []
    for c in ([1, 10] if rapido else [0.3, 1, 3, 10, 30]):
        m.append(("tfidf", "LogReg", f"C={c}", lambda c=c: LogisticRegression(C=c, max_iter=300)))
        m.append(("tfidf", "SVM linear", f"C={c / 10}", lambda c=c: LinearSVC(C=c / 10)))
    for a in ([0.1] if rapido else [0.01, 0.1, 1]):
        m.append(("tfidf", "NB complementar", f"alpha={a}", lambda a=a: ComplementNB(alpha=a)))
    for c in ([10] if rapido else [1, 10, 100]):
        m.append(("emb", "LogReg", f"C={c}", lambda c=c: LogisticRegression(C=c, max_iter=500)))
    m.append(("emb", "SVM linear", "C=1", lambda: LinearSVC(C=1)))
    m.append(("emb", "kNN", "k=15", lambda: KNeighborsClassifier(15, metric="cosine", n_jobs=2)))
    if not rapido:
        m.append(("emb", "Gradient boosting", "padrão", lambda: HistGradientBoostingClassifier(max_iter=150, random_state=SEMENTE)))
    m.append(("ambos", "LogReg", "C=10", lambda: LogisticRegression(C=10, max_iter=500)))
    m.append(("ambos", "SVM linear", "C=1", lambda: LinearSVC(C=1)))
    return m


def uma_dobra(treino, teste, docs, emb, y, ngrama, lista):
    """Treina todos os modelos numa dobra, com o TF-IDF ajustado só no treino."""
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=3, sublinear_tf=True,
                          ngram_range=(1, ngrama), max_features=300000 if ngrama == 2 else None)
    Xt = vec.fit_transform([docs[i] for i in treino])
    Xv = vec.transform([docs[i] for i in teste])
    feats = {"tfidf": (Xt, Xv),
             "emb": (emb[treino], emb[teste]),
             "ambos": (sp.hstack([Xt, sp.csr_matrix(emb[treino])]).tocsr(), sp.hstack([Xv, sp.csr_matrix(emb[teste])]).tocsr())}
    saida = []
    for base, nome, hp, mk in lista:
        if base != "tfidf" and ngrama == 2:
            continue  # as embeddings não dependem dos n-gramas: só se avaliam com unigramas
        a, b = feats[base]
        modelo = mk()
        t0 = time.time()
        modelo.fit(a, y[treino])
        t_fit = time.time() - t0
        t0 = time.time()
        p = modelo.predict(b)
        saida.append((base, nome, hp, teste, p, t_fit, time.time() - t0))
    return saida


def resumir(reg, y, grupos_boot):
    """Linha de resultados a partir das previsões por dobra de um modelo."""
    f1s = [f1_score(y[t], p, average="macro") for t, p in reg["dobras"]]
    idx = np.concatenate([t for t, _ in reg["dobras"]])
    prev = np.concatenate([p for _, p in reg["dobras"]])
    real = y[idx]
    rng = np.random.default_rng(SEMENTE)
    boot = [f1_score(real[i], prev[i], average="macro") for i in (rng.integers(0, len(real), len(real)) for _ in range(N_BOOT))]
    _, _, f1c, _ = precision_recall_fscore_support(real, prev, labels=CLASSES, zero_division=0)
    return {"f1_macro": round(float(np.mean(f1s)), 4), "dp_folds": round(float(np.std(f1s)), 4),
            "f1_agregado": round(float(f1_score(real, prev, average="macro")), 4),
            "ic95_lo": round(float(np.percentile(boot, 2.5)), 4), "ic95_hi": round(float(np.percentile(boot, 97.5)), 4),
            "exatidao": round(accuracy_score(real, prev), 4),
            **{f"f1_{c}": round(float(v), 3) for c, v in zip(CLASSES, f1c)},
            "treino_s": round(float(np.mean(reg["fit"])), 2), "previsao_s_por_1000": round(float(np.sum(reg["pred"]) / len(real) * 1000), 3)}, (idx, prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--emb", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--pasta", type=Path, default=Path("data/classificacao"))
    ap.add_argument("--rapido", action="store_true", help="menos hiperparâmetros (teste do código)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--texto-limpo", type=Path, help="jsonl (url, texto) sem lixo de página (src/lixo_pagina.py --gerar)")
    ap.add_argument("--ablacao", action="store_true", help="só TF-IDF com SVM (todos os C) e LR (C=30): os modelos que interessam")
    ap.add_argument("--variantes", nargs="+", choices=["normal", "mascara"], default=["normal", "mascara"],
                    help="variantes do texto a correr (D040: repetir só a 'mascara' depois de corrigir a máscara)")
    args = ap.parse_args()
    args.pasta.mkdir(parents=True, exist_ok=True)

    df = carregar_dev(args.recolha, args.split)
    if args.texto_limpo:
        limpo = pd.read_json(args.texto_limpo, lines=True).drop_duplicates("url").set_index("url")["texto"]
        df["texto"] = df["url"].map(limpo).fillna(df["texto"])
        print(f"texto limpo: {int((df['texto'] != carregar_dev(args.recolha, args.split)['texto']).sum())} notícias do dev alteradas", flush=True)
    y = df["tipo"].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(df, y, df["grupo"]))
    print(f"dev: {len(df)} notícias; folds {[len(t) for _, t in folds]}", flush=True)

    linhas, oof = [], {}

    def regista(rep, variante, nome, hp, reg):
        r, o = resumir(reg, y, None)
        linhas.append({"representacao": rep, "texto": variante, "modelo": nome, "hiperparametro": hp, **r})
        oof[f"{rep}|{variante}|{nome}|{hp}"] = o
        print(f"{rep:14} {variante:7} {nome:18} {hp:12} F1 {r['f1_macro']:.4f} ± {r['dp_folds']:.4f}  "
              f"[{r['ic95_lo']:.3f}, {r['ic95_hi']:.3f}]  treino {r['treino_s']:.1f}s", flush=True)

    # baselines (não dependem da representação): maioritária e palavras-chave
    regs = {"Maioritária": [], "Palavras-chave": []}
    for t, v in folds:
        regs["Maioritária"].append((v, DummyClassifier(strategy="most_frequent").fit(np.zeros((len(t), 1)), y[t]).predict(np.zeros((len(v), 1)))))
        regs["Palavras-chave"].append((v, regra_palavras(df["texto"].iloc[v])))
    for nome, dob in regs.items():
        regista("baseline", "normal", nome, "-", {"dobras": dob, "fit": [0], "pred": [0]})

    # embeddings alinhadas com o dev
    ne = {}
    for variante in ["normal", "mascara"]:
        f = args.emb / f"{variante}.npy"
        if f.exists():
            urls = pd.read_csv(args.emb / "urls.csv")["url"]
            pos = pd.Series(np.arange(len(urls)), index=urls)
            ne[variante] = np.load(f)[pos[df["url"]].to_numpy()]
        else:
            print(f"AVISO: falta {f}; as variantes com embeddings desse texto ficam de fora", flush=True)

    lista = modelos(args.rapido)
    if args.ablacao:
        lista = [m for m in lista if m[0] == "tfidf" and (m[1] == "SVM linear" or (m[1] == "LogReg" and m[2] == "C=30"))]
    for variante in args.variantes:
        docs = texto_pre(df, variante)
        for ngrama in [1, 2]:
            emb = ne.get(variante)
            sub = [m for m in lista if (m[0] == "tfidf" or (emb is not None and ngrama == 1))]
            if emb is None:
                emb = np.zeros((len(df), 1), dtype=np.float32)
            res = Parallel(n_jobs=args.jobs)(delayed(uma_dobra)(t, v, docs, emb, y, ngrama, sub) for t, v in folds)
            agg = {}
            for dobra in res:
                for base, nome, hp, v, p, tf, tp in dobra:
                    r = agg.setdefault((base, nome, hp), {"dobras": [], "fit": [], "pred": []})
                    r["dobras"].append((v, p)); r["fit"].append(tf); r["pred"].append(tp)
            for (base, nome, hp), reg in agg.items():
                rep = {"tfidf": f"TF-IDF {ngrama}-grama" + ("s" if ngrama == 2 else ""), "emb": "embeddings", "ambos": "TF-IDF+embeddings"}[base]
                regista(rep, variante, nome, hp, reg)

    t = pd.DataFrame(linhas)
    t.to_csv(args.pasta / "cv_resultados.csv", index=False)
    melhores = t.sort_values("f1_macro", ascending=False).groupby(["representacao", "texto", "modelo"]).head(1)
    cab = ["representacao", "texto", "modelo", "hiperparametro", "f1_macro", "dp_folds", "f1_agregado", "ic95_lo", "ic95_hi", "treino_s"]
    md = "| " + " | ".join(cab) + " |\n|" + "---|" * len(cab) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in r) + " |" for r in melhores.sort_values(["texto", "f1_macro"], ascending=[True, False])[cab].itertuples(index=False))
    (args.pasta / "cv_resultados.md").write_text(md + "\n")
    pd.to_pickle(oof, args.pasta / "cv_oof.pkl")
    pd.DataFrame({"url": df["url"], "y": y}).to_csv(args.pasta / "cv_dev_y.csv", index=False)
    print("\nMelhor hiperparâmetro de cada combinação:\n" + melhores.sort_values(["texto", "f1_macro"], ascending=[True, False])[cab].to_string(index=False))


if __name__ == "__main__":
    main()
