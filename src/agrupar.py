"""Aprendizagem não supervisionada (T7): grupos (clustering) e tópicos sobre o corpus de notícias com tipo.

Universo: as 18 757 notícias com tipo de eleição (para_classificacao), sem cópias, **dev e teste juntos**.
Não usa nenhuma etiqueta para aprender, por isso não há fuga de informação para a avaliação supervisionada
(o teste do T6 continua intocado). O tipo, o jornal e o ano só servem para **interpretar** os grupos.

Representações (só o corpo do texto):
  emb_normal / emb_mascara   embeddings de frases (src/embeddings.py)
  lsa_normal / lsa_mascara   TF-IDF (E4, D030; E8 com máscara) reduzido a 100 dimensões por SVD (LSA) e normalizado
"mascara" = as expressões que definem o tipo de eleição substituídas por um marcador neutro (D018): sem ela os
grupos tendem a ser só os cinco tipos; com ela aparecem os temas (campanha, sondagens, resultados, ...).

Métodos:
  kmeans   k-médias, k em GRELHA_K; por k: silhueta (amostra, cosseno), inércia, estabilidade (ARI médio entre
           5 sementes), NMI com o tipo, o jornal e o ano
  nmf      tópicos por fatorização não negativa do TF-IDF; por k: coerência NPMI (10 palavras, coocorrência
           por documento no próprio corpus) e a mesma NMI do tópico dominante

Uso:
    python -m src.agrupar --grelha                          # compara representações e k
    python -m src.agrupar --descrever kmeans emb_mascara 12 # descrição dos grupos (termos, exemplos, distribuição)
    python -m src.agrupar --descrever nmf lsa_mascara 12
"""

import argparse
import hashlib
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize

from src.preprocessar import VERSAO_MASCARA, configuracoes, preparar

SEMENTE = 42
GRELHA_K = [3, 5, 8, 10, 12, 15, 20, 25, 30, 40]
GRELHA_NMF = [5, 8, 10, 12, 15, 20, 25, 30]
N_SEMENTES = 5
AMOSTRA_SIL = 5000
SVD_DIM = 100


def carregar(args):
    s = pd.read_csv(args.split, keep_default_na=False, low_memory=False,
                    usecols=["url", "fonte", "data_pub", "titulo", "tipo", "para_classificacao", "duplicado"])
    s = s[(s["para_classificacao"].astype(str) == "True") & (s["duplicado"].astype(str) != "True")]
    t = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    urls = pd.read_csv(args.emb / "urls.csv")["url"]
    pos = pd.Series(np.arange(len(urls)), index=urls)
    df = s.merge(t, on="url", how="left").dropna(subset=["texto"]).reset_index(drop=True)
    df = df[df["url"].isin(pos.index)].reset_index(drop=True)
    df["ano"] = df["data_pub"].astype(str).str[:4]
    sufixo = ""
    if args.limpo:  # texto sem lixo de página (D037) e as embeddings correspondentes
        limpo = pd.read_json(args.limpo, lines=True).drop_duplicates("url").set_index("url")["texto"]
        df["texto"] = df["url"].map(limpo).fillna(df["texto"])
        sufixo = "_limpo"
    emb = {v: np.load(args.emb / f"{v}{sufixo}.npy")[pos[df["url"]].to_numpy()] for v in ["normal", "mascara"]}
    return df, emb


def tfidf(df, variante, pasta):
    """Matriz TF-IDF (esparsa) e vocabulário, em cache (o pré-processamento demora uns minutos)."""
    f, g, h = pasta / f"tfidf_{variante}.npz", pasta / f"vocab_{variante}.txt", pasta / f"impressao_{variante}.txt"
    # impressão digital dos textos: sem ela, uma cache de uma versão anterior do texto seria reutilizada em silêncio
    # e a versão da máscara: o texto não muda quando a máscara muda, e a cache antiga seria reutilizada (D040)
    marca = "\x00".join(df["texto"]) + (f"\x00mascara={VERSAO_MASCARA}" if variante == "mascara" else "")
    imp = hashlib.md5(marca.encode("utf-8", "ignore")).hexdigest()
    if f.exists() and g.exists() and h.exists() and h.read_text() == imp:
        return sp.load_npz(f), g.read_text().split("\n")
    cfg = configuracoes()["E4" if variante == "normal" else "E8"][1]
    docs = [" ".join(preparar(x, cfg)) for x in df["texto"]]
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=5, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(docs).tocsr()
    sp.save_npz(f, X)
    g.write_text("\n".join(vec.get_feature_names_out()))
    h.write_text(imp)
    return X, list(vec.get_feature_names_out())


def representacoes(df, emb, pasta):
    reps, mats = {}, {}
    for v in ["normal", "mascara"]:
        reps[f"emb_{v}"] = emb[v]
        X, vocab = tfidf(df, v, pasta)
        mats[v] = (X, vocab)
        svd = TruncatedSVD(SVD_DIM, random_state=SEMENTE)
        reps[f"lsa_{v}"] = normalize(svd.fit_transform(X))
        print(f"LSA {v}: variância explicada {svd.explained_variance_ratio_.sum():.2f}", flush=True)
    return reps, mats


def externas(rotulos, df):
    return {f"nmi_{c}": round(normalized_mutual_info_score(df[c], rotulos), 3) for c in ["tipo", "fonte", "ano"]}


def avaliar_k(nome, X, k, df):
    """Uma linha da grelha de k-médias."""
    t0 = time.time()
    km = KMeans(k, n_init=5, random_state=SEMENTE).fit(X)
    rot = km.labels_
    sil = silhouette_score(X, rot, sample_size=AMOSTRA_SIL, random_state=SEMENTE)
    corridas = [KMeans(k, n_init=1, random_state=SEMENTE + 1 + i).fit_predict(X) for i in range(N_SEMENTES)]
    ari = np.mean([adjusted_rand_score(a, b) for a, b in combinations(corridas, 2)])
    tam = np.bincount(rot, minlength=k)
    return {"representacao": nome, "k": k, "silhueta": round(float(sil), 3), "inercia": round(float(km.inertia_), 1),
            "estabilidade_ari": round(float(ari), 3), "menor_grupo": int(tam.min()), "maior_grupo": int(tam.max()),
            **externas(rot, df), "segundos": round(time.time() - t0, 1)}


def npmi(Xb, df_cnt, topo, n):
    """Coerência NPMI média de um tópico: pares das suas palavras de topo, coocorrência por documento."""
    co = (Xb[:, topo].T @ Xb[:, topo]).toarray() / n
    p = df_cnt[topo] / n
    v = []
    for i, j in combinations(range(len(topo)), 2):
        if co[i, j] <= 0:
            v.append(-1.0)
        else:
            v.append(np.log(co[i, j] / (p[i] * p[j])) / -np.log(co[i, j]))
    return float(np.mean(v))


def avaliar_nmf(variante, X, k, df):
    t0 = time.time()
    X = X.copy()  # o joblib entrega a matriz só de leitura e o NMF precisa de a poder reordenar
    m = NMF(k, init="nndsvda", max_iter=300, tol=1e-3, random_state=SEMENTE)
    W = m.fit_transform(X)
    Xb = (X > 0).astype(np.float32).tocsr()
    cnt = np.asarray(Xb.sum(axis=0)).ravel()
    coer = [npmi(Xb, cnt, np.argsort(-m.components_[t])[:10], X.shape[0]) for t in range(k)]
    rot = W.argmax(axis=1)
    tam = np.bincount(rot, minlength=k)
    return {"representacao": f"nmf_{variante}", "k": k, "coerencia_npmi": round(float(np.mean(coer)), 3),
            "coerencia_min": round(float(np.min(coer)), 3), "menor_grupo": int(tam.min()), "maior_grupo": int(tam.max()),
            **externas(rot, df), "segundos": round(time.time() - t0, 1)}


def tabela_md(t):
    cab = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False))


def grelha(df, reps, mats, args):
    if args.so in ("ambos", "kmeans"):
        linhas = Parallel(n_jobs=args.jobs)(delayed(avaliar_k)(n, X, k, df) for n, X in reps.items() for k in GRELHA_K
                                            if not args.reps or n in args.reps)
        t = pd.DataFrame(linhas)
        t.to_csv(args.pasta / "kmeans_grelha.csv", index=False)
        (args.pasta / "kmeans_grelha.md").write_text(tabela_md(t) + "\n")
        print(t.drop(columns=["inercia", "segundos"]).to_string(index=False), flush=True)
    if args.so == "kmeans":
        return
    linhas = Parallel(n_jobs=args.jobs)(delayed(avaliar_nmf)(v, mats[v][0], k, df) for v in ["normal", "mascara"] for k in GRELHA_NMF)
    t = pd.DataFrame(linhas)
    t.to_csv(args.pasta / "nmf_grelha.csv", index=False)
    (args.pasta / "nmf_grelha.md").write_text(tabela_md(t) + "\n")
    print(t.drop(columns=["segundos"]).to_string(index=False), flush=True)


def descrever(metodo, rep, k, df, reps, mats, args):
    """Termos, exemplos e distribuição de cada grupo/tópico."""
    variante = rep.split("_")[-1]
    X, vocab = mats[variante]
    vocab = np.array(vocab)
    if metodo == "kmeans":
        km = KMeans(k, n_init=10, random_state=SEMENTE).fit(reps[rep])
        rot = km.labels_
        dist = ((reps[rep] - km.cluster_centers_[rot]) ** 2).sum(axis=1)  # distância ao centro do próprio grupo
        media_geral = np.asarray(X.mean(axis=0)).ravel()
        pontuacao = lambda g: np.asarray(X[rot == g].mean(axis=0)).ravel() - media_geral
    else:
        m = NMF(k, init="nndsvda", max_iter=300, tol=1e-3, random_state=SEMENTE)
        W = m.fit_transform(X)
        rot = W.argmax(axis=1)
        dist = -W.max(axis=1)  # o mais representativo é o de maior peso no seu tópico
        pontuacao = lambda g: m.components_[g]
    df = df.assign(grupo=rot)
    out = [f"# {metodo} · {rep} · k={k}\n"]
    for g in sorted(df["grupo"].unique(), key=lambda g: -(rot == g).sum()):
        idx = np.where(rot == g)[0]
        termos = ", ".join(vocab[np.argsort(-pontuacao(g))[:12]])
        out.append(f"## Grupo {g} — {len(idx)} notícias ({len(idx) / len(df):.1%})\n")
        out.append(f"**Termos:** {termos}\n")
        tipos = df.loc[idx, "tipo"].value_counts(normalize=True).head(3)
        jorn = df.loc[idx, "fonte"].value_counts(normalize=True).head(3)
        anos = df.loc[idx, "ano"].value_counts(normalize=True).head(3)
        out.append("**Tipo:** " + ", ".join(f"{a} {b:.0%}" for a, b in tipos.items()) +
                   " · **Jornal:** " + ", ".join(f"{a} {b:.0%}" for a, b in jorn.items()) +
                   " · **Ano:** " + ", ".join(f"{a} {b:.0%}" for a, b in anos.items()) + "\n")
        out.append("**Exemplos (os mais próximos do centro):**\n")
        for i in idx[np.argsort(dist[idx])[:3]]:
            out.append(f"- [{df.loc[i, 'fonte']} {df.loc[i, 'data_pub']}] {df.loc[i, 'titulo'][:110]}")
        out.append("")
    f = args.pasta / f"descricao_{metodo}_{rep}_{k}.md"
    f.write_text("\n".join(out))
    df[["url", "fonte", "data_pub", "tipo", "grupo"]].to_csv(args.pasta / f"atribuicao_{metodo}_{rep}_{k}.csv", index=False)
    # cruzamentos para a D017: que fração das notícias de cada jornal / de cada ano cai em cada grupo
    for col, nome in [("fonte", "jornal"), ("ano", "ano"), ("tipo", "tipo")]:
        c = pd.crosstab(df[col], df["grupo"], normalize="index").round(3)
        c.insert(0, "n", df[col].value_counts().reindex(c.index))
        c.to_csv(args.pasta / f"por_{nome}_{metodo}_{rep}_{k}.csv")
    print("\n".join(out))
    print(f"\ngravado {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--emb", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--pasta", type=Path, default=Path("data/agrupamento"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limpo", type=Path, help="jsonl (url, texto) sem lixo de página; usar com --pasta data/agrupamento_limpo")
    ap.add_argument("--grelha", action="store_true")
    ap.add_argument("--so", choices=["ambos", "kmeans", "nmf"], default="ambos", help="com --grelha: só um dos métodos")
    ap.add_argument("--reps", nargs="+", help="com --grelha: só estas representações no k-médias (ex.: lsa_mascara)")
    ap.add_argument("--descrever", nargs=3, metavar=("METODO", "REPRESENTACAO", "K"))
    args = ap.parse_args()
    args.pasta.mkdir(parents=True, exist_ok=True)
    df, emb = carregar(args)
    print(f"{len(df)} notícias; tipos {df['tipo'].value_counts().to_dict()}", flush=True)
    reps, mats = representacoes(df, emb, args.pasta)
    if args.grelha:
        grelha(df, reps, mats, args)
    if args.descrever:
        metodo, rep, k = args.descrever
        descrever(metodo, rep, int(k), df, reps, mats, args)


if __name__ == "__main__":
    main()
