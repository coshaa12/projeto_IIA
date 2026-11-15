"""Extensão da grelha de hiperparâmetros do T6 e escolha pelo critério pré-registado (D046).

Só usa o **dev** do esquema A (15 005 notícias), com as MESMAS dobras de src/classificar.py
(GroupKFold(5) por grupo de quase-duplicados, D022). Não abre o teste de A nem os esquemas C e D.
Não altera nenhum script nem resultado existente: lê as previsões guardadas em data/classificacao/ (texto normal) e
data/classificacao_d040/ (texto com máscara, D040) e escreve só em data/classificacao_grelha/.

Três modos (um por corrida):
    python -m src.grelha_estendida --dispersao   # só lê: dispersão entre dobras dos resultados guardados (justifica as margens da D046)
    python -m src.grelha_estendida --simular     # só lê: aplica o critério da D046 à grelha guardada (não treina)
    python -m src.grelha_estendida --correr      # treina as configurações novas (CV no dev), com ponto de controlo por bloco
    python -m src.grelha_estendida --analisar    # aplica o critério à grelha guardada + nova; escreve selecao.md e sensibilidade.csv

Critério (texto integral na D046, docs/decisoes.md):
  métrica = média do F1-macro das 5 dobras; melhor = maior média; EP = dp(ddof=1) das dobras do melhor / sqrt(5);
  escolhido = a configuração MAIS SIMPLES (menor C; maior alpha; maior k) com média >= melhor - 1 EP;
  uma configuração nova que não converge (n_iter_ >= max_iter) em alguma dobra não pode ser a escolhida;
  se o melhor está no extremo complexo da grelha, estende-se um passo (só com nova aprovação).
  Tabela de sensibilidade (só descritiva): o escolhido com (a) 1 EP, (b) margem 0,001, (c) margem 0,002, (d) máximo puro.
"""

import argparse
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from src.classificar import CLASSES, N_FOLDS, SEMENTE, texto_pre
from src.preprocessar import carregar_dev

PASTA = Path("data/classificacao_grelha")
GUARDADOS = {"normal": Path("data/classificacao"), "mascara": Path("data/classificacao_d040")}
N_DEV = 15005
N_BOOT = 2000
MARGENS_FIXAS = (0.001, 0.002)
BAL = "SVM linear (class_weight=balanced)"
# grelhas das configurações novas (os valores já guardados não se repetem, salvo os pontos de controlo)
SVM_C = [3, 10, 30, 100]          # 3 = controlo
LR_C = [30, 100, 300]             # 30 = controlo
BAL_C = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
EMB_LR = [100, 300, 1000]         # 100 = controlo
EMB_SVM = [0.3, 1, 10]            # 1 = controlo
EMB_KNN = [5, 15, 50]             # 15 = controlo
CTRL = {("svm", 3), ("lr", 30), ("lremb", 100), ("svmemb", 1), ("knn", 15)}
NOMES = {"svm": "SVM linear", "lr": "LogReg", "svmbal": BAL, "lremb": "LogReg", "svmemb": "SVM linear", "knn": "kNN"}


# ------------------------------------------------------------------ dados e dobras

def dados():
    df = carregar_dev(Path("data/recolha"), Path("data/split/split.csv"))
    y = df["tipo"].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(df, y, df["grupo"]))
    assert len(df) == N_DEV, f"dev com {len(df)} notícias, esperava {N_DEV}"
    assert [len(v) for _, v in folds] == [3001] * 5, "as dobras já não são as da D046"
    return df, y, folds


def f1_macro_conf(real, prev):
    """F1-macro a partir da matriz de confusão (inteiros 0..4); igual ao de sklearn quando as 5 classes existem."""
    cm = np.bincount(real * 5 + prev, minlength=25).reshape(5, 5)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


# ------------------------------------------------------------------ grelha guardada

def carregar_guardado(y_int, tam):
    """Registos das previsões guardadas: lista de dicts (familia, valor, f1 por dobra, idx, prev, origem)."""
    regs = []
    for texto, pasta in GUARDADOS.items():
        oof = pd.read_pickle(pasta / "cv_oof.pkl")
        for chave, (idx, prev) in oof.items():
            rep, tx, modelo, hp = chave.split("|")
            if tx != texto or modelo == "Gradient boosting" or rep in ("baseline", "TF-IDF+embeddings"):
                continue
            if rep == "embeddings" and texto != "normal":
                continue  # embeddings com máscara: máscara antiga das embeddings (D040, ponto 2), não se afina
            nome, valor = hp.split("=")
            p = np.array([CLASSES.index(v) for v in prev])
            f1 = [f1_macro_conf(y_int[idx[a:b]], p[a:b]) for a, b in zip(tam[:-1], tam[1:])]
            regs.append(dict(rep=rep, texto=texto, modelo=modelo, param=nome, valor=float(valor), f1=np.array(f1),
                             idx=idx, prev=p, origem="guardado", conv=None, n_iter=None, max_iter=None, treino_s=None))
    return regs


def familia(r):
    return (r["rep"], r["texto"], r["modelo"])


def mais_simples_primeiro(fam):
    """C ascendente (menos complexo = mais regularizado); alpha e k descendentes."""
    c = fam[0]["param"] == "C"
    return sorted(fam, key=lambda r: r["valor"] if c else -r["valor"])


def extremo_complexo(fam):
    c = fam[0]["param"] == "C"
    return max(r["valor"] for r in fam) if c else min(r["valor"] for r in fam)


def ep(f1):
    return float(np.std(f1, ddof=1) / np.sqrt(len(f1)))


def escolher(fam, margem):
    """margem: 'ep' | número >= 0. Devolve (melhor, escolhido, limiar). Empates exatos do melhor: o mais simples."""
    ordem = mais_simples_primeiro(fam)
    medias = [r["f1"].mean() for r in ordem]
    i_melhor = int(np.argmax(np.round(medias, 12)))  # argmax devolve o primeiro, logo o mais simples
    melhor = ordem[i_melhor]
    m = ep(melhor["f1"]) if margem == "ep" else float(margem)
    limiar = melhor["f1"].mean() - m
    for r in ordem:
        if r["f1"].mean() >= limiar - 1e-12 and r["conv"] is not False:
            return melhor, r, limiar
    return melhor, melhor, limiar


def no_limite(fam, melhor):
    return melhor["valor"] == extremo_complexo(fam)


def bootstrap_dif(a, b, y_int, n=N_BOOT):
    """Diferença do F1-macro agregado (a - b) com IC95 por bootstrap de notícias (semente 42); a e b com o mesmo idx."""
    ordem = np.argsort(a["idx"])
    real = y_int[a["idx"]][ordem]
    pa, pb = a["prev"][ordem], b["prev"][np.argsort(b["idx"])]
    rng = np.random.default_rng(SEMENTE)
    d = np.empty(n)
    for k in range(n):
        i = rng.integers(0, len(real), len(real))
        d[k] = f1_macro_conf(real[i], pa[i]) - f1_macro_conf(real[i], pb[i])
    return f1_macro_conf(real, pa) - f1_macro_conf(real, pb), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def rotulo(r):
    v = f"{r['valor']:g}"
    return f"{r['param']}={v}"


def rotulo_esc(r):
    """Rótulo da configuração escolhida, com aviso se não convergiu (só apresentação; a regra 5 da D046 não muda)."""
    return rotulo(r) + (" [não convergiu]" if r["conv"] is False else "")


def tabela_familia(fam, y_int):
    """Markdown da família + linha de decisão. Devolve (texto, linha de sensibilidade)."""
    ordem = mais_simples_primeiro(fam)
    melhor, esc, lim = escolher(fam, "ep")
    ep_m = ep(melhor["f1"])
    cab = ("| " + fam[0]["param"] + " | origem | F1-macro (média) | dp (ddof=1) | EP | média - melhor (média ± EP emparelhado) "
           "| convergiu | n_iter máx/max_iter |\n|---|---|---|---|---|---|---|---|\n")
    linhas = []
    for r in ordem:
        d = r["f1"] - melhor["f1"]
        conv = "n/d" if r["conv"] is None else ("sim" if r["conv"] else "NÃO")
        ni = "n/d" if r["n_iter"] is None else f"{r['n_iter']}/{r['max_iter']}"
        linhas.append(f"| {r['valor']:g} | {r['origem']} | {r['f1'].mean():.4f} | {np.std(r['f1'], ddof=1):.4f} | {ep(r['f1']):.4f} | "
                      f"{d.mean():+.4f} ± {ep(d) if r is not melhor else 0:.4f} | {conv} | {ni} |")
    lim_flag = no_limite(fam, melhor)
    esc_all = {k: escolher(fam, m)[1] for k, m in [("1EP", "ep"), ("0.001", 0.001), ("0.002", 0.002), ("max", 0.0)]}
    txt = (f"### {fam[0]['rep']} | texto {fam[0]['texto']} | {fam[0]['modelo']}\n\n" + cab + "\n".join(linhas) + "\n\n"
           f"- Melhor: {rotulo(melhor)} (F1 {melhor['f1'].mean():.4f}, EP {ep_m:.4f}); limiar 1 EP = {lim:.4f}; "
           f"melhor no extremo complexo da grelha: **{'SIM' if lim_flag else 'não'}**.\n"
           f"- Escolhido pela regra (1 EP): **{rotulo(esc)}** (F1 {esc['f1'].mean():.4f}).\n")
    if esc is not melhor:
        dif, lo, hi = bootstrap_dif(esc, melhor, y_int)
        txt += (f"- Escolhido menos melhor (descritivo, não influencia a escolha): diferença emparelhada por dobra "
                f"{(esc['f1'] - melhor['f1']).mean():+.4f}; F1 agregado {dif:+.4f}, IC95 bootstrap de notícias [{lo:+.4f}; {hi:+.4f}] "
                f"({N_BOOT} réplicas, semente {SEMENTE}).\n")
    txt += "\n"
    sens = dict(rep=fam[0]["rep"], texto=fam[0]["texto"], modelo=fam[0]["modelo"], param=fam[0]["param"],
                melhor=rotulo(melhor), f1_melhor=round(melhor["f1"].mean(), 4), ep_melhor=round(ep_m, 4), melhor_no_limite=lim_flag,
                **{f"escolha_{k}": rotulo_esc(v) for k, v in esc_all.items()},
                **{f"f1_{k}": round(v["f1"].mean(), 4) for k, v in esc_all.items()},
                escolhas_diferentes=len({rotulo_esc(v) for v in esc_all.values()}) > 1)
    return txt, sens


def ordenar_familias(regs):
    fams = {}
    for r in regs:
        fams.setdefault(familia(r), []).append(r)
    ordem_rep = {"TF-IDF 1-grama": 0, "TF-IDF 2-gramas": 1, "embeddings": 2}
    return [fams[k] for k in sorted(fams, key=lambda k: (k[1], ordem_rep.get(k[0], 9), k[2]))]


def relatorio(regs, y_int, titulo, ficheiro_md, ficheiro_csv=None):
    partes, sens = [f"# {titulo}\n"], []
    for fam in ordenar_familias(regs):
        t, s = tabela_familia(fam, y_int)
        partes.append(t)
        sens.append(s)
    s = pd.DataFrame(sens)
    cols = ["rep", "texto", "modelo", "melhor", "melhor_no_limite", "escolha_1EP", "escolha_0.001", "escolha_0.002", "escolha_max", "escolhas_diferentes"]
    md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in lin) + " |" for lin in s[cols].itertuples(index=False))
    resumo = "## Tabela de sensibilidade (só descritiva; a regra de escolha é a de 1 EP)\n\n" + md + "\n"
    ficheiro_md.write_text("\n".join(partes) + "\n" + resumo)
    if ficheiro_csv is not None:
        s.to_csv(ficheiro_csv, index=False)
    print("\n".join(partes) + "\n" + resumo)
    return s


# ------------------------------------------------------------------ treino das configurações novas

def construir(tipo, c):
    if tipo == "svm":
        return LinearSVC(C=c, random_state=SEMENTE)
    if tipo == "svmbal":
        return LinearSVC(C=c, class_weight="balanced", random_state=SEMENTE)
    if tipo == "lr":
        return LogisticRegression(C=c, max_iter=300)
    if tipo == "lremb":
        return LogisticRegression(C=c, max_iter=500)
    if tipo == "svmemb":
        return LinearSVC(C=c, random_state=SEMENTE)
    if tipo == "knn":
        return KNeighborsClassifier(int(c), metric="cosine", n_jobs=1)
    raise ValueError(tipo)


def plano(extra):
    """Blocos de trabalho: nome -> (texto, ngrama|None, [(tipo, valor)])."""
    blocos = {}
    for texto in ("normal", "mascara"):
        for ng in (1, 2):
            blocos[f"tfidf{ng}_{texto}"] = (texto, ng, [("svm", c) for c in SVM_C] + [("lr", c) for c in LR_C])
        blocos[f"tfidf2_{texto}_bal"] = (texto, 2, [("svmbal", c) for c in BAL_C])
    blocos["emb_normal"] = ("normal", None, [("lremb", c) for c in EMB_LR] + [("svmemb", c) for c in EMB_SVM] + [("knn", c) for c in EMB_KNN])
    if extra:  # passo de extensão: só valores novos, sem controlos
        novo = {}
        for nome, (texto, ng, itens) in blocos.items():
            ti = {(t, c) for t in {t for t, _ in itens} if t in extra and (extra[t][1] is None or nome in extra[t][1]) for c in extra[t][0]}
            if ti:
                novo[nome] = (texto, ng, sorted(ti))
        return novo
    return blocos


def chave_de(rep, texto, tipo, c):
    return f"{rep}|{texto}|{NOMES[tipo]}|{'k' if tipo == 'knn' else 'C'}={c:g}"


def uma_tarefa(bloco, dobra, tr, va, docs, emb, y, ng, itens, texto):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if ng is not None:
        vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=3, sublinear_tf=True,
                              ngram_range=(1, ng), max_features=300000 if ng == 2 else None)
        Xt = vec.fit_transform([docs[i] for i in tr])
        Xv = vec.transform([docs[i] for i in va])
        rep = f"TF-IDF {ng}-grama" + ("s" if ng == 2 else "")
    else:
        Xt, Xv, rep = emb[tr], emb[va], "embeddings"
    saida = []
    for tipo, c in itens:
        m = construir(tipo, c)
        t0 = time.time()
        m.fit(Xt, y[tr])
        tf = time.time() - t0
        p = m.predict(Xv)
        ni = int(np.max(m.n_iter_)) if hasattr(m, "n_iter_") else None
        saida.append((chave_de(rep, texto, tipo, c), tipo, c, p, tf, ni, getattr(m, "max_iter", None)))
    return bloco, dobra, va, saida


def guarda_d046():
    t = Path("docs/decisoes.md").read_text()
    m = re.search(r"^## D046.*?(?=^## D0\d\d|\Z)", t, flags=re.S | re.M)
    if not m or "Estado: **aprovada**" not in m.group(0):
        raise SystemExit("RECUSADO: não há D046 com 'Estado: **aprovada**' em docs/decisoes.md. O critério tem de estar registado antes de correr.")


def correr(args):
    guarda_d046()
    PASTA.mkdir(parents=True, exist_ok=True)
    (PASTA / "blocos").mkdir(exist_ok=True)
    extra = {}
    for item in args.extra or []:
        t, v = item.split("=")
        v, _, so_blocos = v.partition("@")  # svm=300@tfidf2_normal: só nesse(s) bloco(s), separados por vírgulas
        extra[t] = ([float(x) for x in v.split(",")], so_blocos.split(",") if so_blocos else None)
    sufixo = args.sufixo
    df, y, folds = dados()
    blocos = plano(extra)
    pendentes = {n: b for n, b in blocos.items() if not (PASTA / "blocos" / f"{n}{sufixo}.pkl").exists()}
    print(f"dev: {len(df)} notícias; dobras {[len(v) for _, v in folds]}; blocos pendentes: {list(pendentes)}", flush=True)
    if not pendentes:
        return
    docs = {t: texto_pre(df, t) for t in {b[0] for b in pendentes.values() if b[1] is not None}}
    emb = None
    if any(b[1] is None for b in pendentes.values()):
        urls = pd.read_csv("data/embeddings/urls.csv")["url"]
        pos = pd.Series(np.arange(len(urls)), index=urls)
        emb = np.load("data/embeddings/normal.npy")[pos[df["url"]].to_numpy()]
    custo = {"tfidf2": 3, "emb": 2, "tfidf1": 1}
    tarefas = [(n, k, tr, va) for n, b in pendentes.items() for k, (tr, va) in enumerate(folds)]
    tarefas.sort(key=lambda t: -custo.get(t[0].split("_")[0], 1) - (1 if t[0].endswith("_bal") else 0))
    t0 = time.time()
    feitos, acum = {n: 0 for n in pendentes}, {n: {} for n in pendentes}
    gen = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(uma_tarefa)(n, k, tr, va, docs.get(pendentes[n][0]) if pendentes[n][1] is not None else None, emb, y,
                            pendentes[n][1], pendentes[n][2], pendentes[n][0]) for n, k, tr, va in tarefas)
    for bloco, dobra, va, saida in gen:
        for chave, tipo, c, p, tf, ni, mi in saida:
            r = acum[bloco].setdefault(chave, dict(tipo=tipo, valor=float(c), dobras={}, fit={}, n_iter={}, max_iter=mi))
            r["dobras"][dobra], r["fit"][dobra], r["n_iter"][dobra] = (va, p), tf, ni
        feitos[bloco] += 1
        print(f"[{time.time() - t0:6.0f}s] {bloco} dobra {dobra} feita ({feitos[bloco]}/{N_FOLDS})", flush=True)
        if feitos[bloco] == N_FOLDS:
            pd.to_pickle(acum[bloco], PASTA / "blocos" / f"{bloco}{sufixo}.pkl")
            print(f"[{time.time() - t0:6.0f}s] BLOCO {bloco} gravado", flush=True)
        if (time.time() - t0) / 60 > args.limite_min:
            print(f"GUARDA: passaram {args.limite_min} min; paro (blocos já gravados ficam). Retomar volta a correr só os pendentes.", flush=True)
            break
    print(f"fim: {(time.time() - t0) / 60:.1f} min; blocos completos {[n for n, f in feitos.items() if f == N_FOLDS]}", flush=True)


# ------------------------------------------------------------------ análise

def carregar_novos(y_int, folds):
    """Registos das configurações novas gravadas em data/classificacao_grelha/blocos/*.pkl."""
    regs = []
    for f in sorted((PASTA / "blocos").glob("*.pkl")):
        for chave, r in pd.read_pickle(f).items():
            rep, texto, modelo, hp = chave.split("|")
            nome, valor = hp.split("=")
            ks = sorted(r["dobras"])
            assert ks == list(range(N_FOLDS)), f"{f.name}: dobras incompletas em {chave}"
            idx = np.concatenate([r["dobras"][k][0] for k in range(N_FOLDS)])
            prev = np.array([CLASSES.index(v) for v in np.concatenate([r["dobras"][k][1] for k in range(N_FOLDS)])])
            assert np.array_equal(idx, np.concatenate([v for _, v in folds])), f"{chave}: dobras diferentes das de classificar.py"
            tam = np.cumsum([0] + [len(r["dobras"][k][0]) for k in range(N_FOLDS)])
            f1 = np.array([f1_macro_conf(y_int[idx[a:b]], prev[a:b]) for a, b in zip(tam[:-1], tam[1:])])
            ni = [r["n_iter"][k] for k in range(N_FOLDS)]
            conv = None if ni[0] is None else all(n < r["max_iter"] for n in ni)
            regs.append(dict(rep=rep, texto=texto, modelo=modelo, param=nome, valor=float(valor), f1=f1, idx=idx, prev=prev,
                             origem="novo", conv=conv, n_iter=None if ni[0] is None else max(ni), max_iter=r["max_iter"],
                             treino_s=float(np.mean(list(r["fit"].values()))), tipo=r["tipo"]))
    return regs


def combinar(guardados, novos):
    """Guardados + novos; um ponto de controlo (mesma família e valor que um guardado) não entra na seleção: serve para
    verificar a reprodução e para registar n_iter_ (anexado ao registo guardado). Devolve (registos, tabela de controlos)."""
    por_chave = {(familia(r), r["valor"]): r for r in guardados}
    controlos, regs = [], list(guardados)
    for n in novos:
        g = por_chave.get((familia(n), n["valor"]))
        if g is None:
            regs.append(n)
        else:
            controlos.append(dict(familia=" | ".join(familia(n)), valor=n["valor"], f1_guardado=round(g["f1"].mean(), 4),
                                  f1_novo=round(n["f1"].mean(), 4), dif=round(n["f1"].mean() - g["f1"].mean(), 4),
                                  prev_iguais=round(float((n["prev"][np.argsort(n["idx"])] == g["prev"][np.argsort(g["idx"])]).mean()), 4),
                                  convergiu=n["conv"], n_iter=n["n_iter"], max_iter=n["max_iter"]))
            g["conv"], g["n_iter"], g["max_iter"] = n["conv"], n["n_iter"], n["max_iter"]
    return regs, pd.DataFrame(controlos)


def dispersao(regs):
    """Dispersão entre dobras dos resultados guardados (para justificar as margens fixas)."""
    linhas_ep, difs = [], []
    for fam in ordenar_familias(regs):
        ordem = mais_simples_primeiro(fam)
        for r in ordem:
            linhas_ep.append(dict(familia=" | ".join(familia(r)), valor=r["valor"], media=r["f1"].mean(), dp=np.std(r["f1"], ddof=1), ep=ep(r["f1"])))
        for a, b in zip(ordem[:-1], ordem[1:]):
            d = b["f1"] - a["f1"]
            difs.append(dict(familia=" | ".join(familia(a)), de=a["valor"], para=b["valor"], dif_media=d.mean(), ep_emparelhado=ep(d)))
    e, d = pd.DataFrame(linhas_ep), pd.DataFrame(difs)
    melhores = pd.DataFrame([dict(familia=" | ".join(familia(f[0])), **{k: v for k, v in zip(["ep"], [ep(escolher(f, 'ep')[0]['f1'])])}) for f in ordenar_familias(regs)])
    return e, d, melhores


def representante(fam):
    """Melhor configuração que convirja (regra 5): é a que representa a família na regra 8 (D046)."""
    ok = [r for r in fam if r["conv"] is not False]
    return max(ok, key=lambda r: round(r["f1"].mean(), 12))


def regra8(regs, ficheiro_md):
    """Regra 8 da D046 sem arredondar: a família mais simples fica, salvo se a média do melhor (convergente) da outra
    exceder a do melhor (convergente) da mais simples em mais de 1 EP (EP desse melhor da mais simples). Só dev."""
    fam = {}
    for r in regs:
        fam.setdefault(familia(r), []).append(r)
    S, B = "TF-IDF 1-grama", "TF-IDF 2-gramas"
    pares = []
    for tx in ("normal", "mascara"):
        pares += [(f"SVM, unigramas ou bigramas, texto {tx}", (S, tx, "SVM linear"), (B, tx, "SVM linear")),
                  (f"LR, unigramas ou bigramas, texto {tx}", (S, tx, "LogReg"), (B, tx, "LogReg")),
                  (f"SVM bigramas, sem ou com class_weight, texto {tx}", (B, tx, "SVM linear"), (B, tx, BAL))]
    cab = ("| comparação | mais simples: melhor convergente | média | EP | outra: melhor convergente | média | ganho da outra | ganho − EP | "
           "diferença emparelhada por dobra (média ± EP) | resultado |\n|" + "---|" * 10 + "\n")
    linhas = []
    for nome, s, o in pares:
        a, b = representante(fam[s]), representante(fam[o])
        ganho, e, d = b["f1"].mean() - a["f1"].mean(), ep(a["f1"]), b["f1"] - a["f1"]
        linhas.append(f"| {nome} | {s[0]} C={a['valor']:g} | {a['f1'].mean():.6f} | {e:.6f} | {o[0]} C={b['valor']:g} | {b['f1'].mean():.6f} | "
                      f"{ganho:+.6f} | {ganho - e:+.6f} | {d.mean():+.6f} ± {ep(d):.6f} | {'ganha a outra' if ganho > e else 'fica a mais simples'} |")
    txt = ("# Regra 8 da D046 aplicada aos resultados do dev (sem arredondar; nada treinado)\n\n"
           "Representante de cada família = a sua melhor configuração que convirja (regra 5). EP = dp(ddof=1) das 5 dobras / √5 do "
           "representante da família mais simples. 'Resultado' é aritmética sobre o dev; a lista final do que vai ao teste fixa-se "
           "na Fase B com a aprovação do Gonçalo.\n\n" + cab + "\n".join(linhas) + "\n")
    ficheiro_md.write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dispersao", action="store_true")
    g.add_argument("--simular", action="store_true")
    g.add_argument("--correr", action="store_true")
    g.add_argument("--analisar", action="store_true")
    g.add_argument("--regra8", action="store_true", help="só lê: regra 8 da D046 (entre famílias) sem arredondar")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limite-min", type=float, default=40, help="guarda de tempo: pára de lançar tarefas passados estes minutos")
    ap.add_argument("--extra", nargs="+", help="passo de extensão (só com aprovação), por exemplo svm=300,1000 lr=1000@tfidf1_normal,tfidf2_mascara")
    ap.add_argument("--sufixo", default="", help="sufixo dos ficheiros de um passo extra (por exemplo _passo2)")
    args = ap.parse_args()

    if args.correr:
        return correr(args)

    PASTA.mkdir(parents=True, exist_ok=True)
    df, y, folds = dados()
    y_int = np.array([CLASSES.index(v) for v in y])
    tam = np.cumsum([0] + [len(v) for _, v in folds])
    guardados = carregar_guardado(y_int, tam)
    print(f"registos guardados lidos: {len(guardados)} (famílias: {len(ordenar_familias(guardados))})")

    if args.dispersao:
        e, d, _ = dispersao(guardados)
        pd.set_option("display.width", 220)
        print("EP por configuração (todas as guardadas):\n", e["ep"].describe().round(4).to_string())
        print("\nEP do melhor de cada família:")
        mel = [(" | ".join(familia(f[0])), round(ep(escolher(f, 'ep')[0]['f1']), 4)) for f in ordenar_familias(guardados)]
        print(pd.DataFrame(mel, columns=["familia", "ep_melhor"]).to_string(index=False))
        print("\ndiferenças entre C vizinhos (|dif_media| e EP emparelhado):\n", d[["dif_media", "ep_emparelhado"]].abs().describe().round(4).to_string())
        print("\nvizinhos no topo da grelha (dois últimos valores de cada família):")
        print(d.groupby("familia").tail(1).round(4).to_string(index=False))
        return

    if args.simular:
        relatorio(guardados, y_int, "Simulação do critério da D046 sobre a grelha JÁ guardada (nada foi treinado)", PASTA / "simulacao.md", PASTA / "simulacao_sensibilidade.csv")
        return

    if args.regra8:
        regs8, _ = combinar(guardados, carregar_novos(y_int, folds))
        return regra8(regs8, PASTA / "regra8.md")

    novos = carregar_novos(y_int, folds)
    regs, controlos = combinar(guardados, novos)
    pd.set_option("display.width", 220)
    print("\nPontos de controlo (reprodução dos valores guardados; tolerância declarada na D046: |dif| <= 0,001):\n", controlos.to_string(index=False))
    controlos.to_csv(PASTA / "controlos.csv", index=False)
    cn = pd.DataFrame([dict(rep=r["rep"], texto=r["texto"], modelo=r["modelo"], hiperparametro=rotulo(r), f1_macro=round(r["f1"].mean(), 4),
                            dp_ddof1=round(np.std(r["f1"], ddof=1), 4), ep=round(ep(r["f1"]), 4), **{f"f1_dobra{i + 1}": round(v, 4) for i, v in enumerate(r["f1"])},
                            treino_s=round(r["treino_s"], 2), n_iter_max=r["n_iter"], max_iter=r["max_iter"], convergiu_todas=r["conv"])
                       for r in novos])
    cn.to_csv(PASTA / "cv_extensao.csv", index=False)
    relatorio(regs, y_int, "Seleção pelo critério da D046 (grelha guardada + extensão)", PASTA / "selecao.md", PASTA / "sensibilidade.csv")


if __name__ == "__main__":
    main()
