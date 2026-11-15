"""Teste de A (D047): congelar os modelos, abrir o teste UMA vez, com trava, e medir.

Protocolo fixado na D047 (docs/decisoes.md) antes de existir este código. Modelos: M0 maioritária, M1 palavras-chave,
M2 TF-IDF 1-2-gramas + SVM (C=3), M3 o mesmo com a máscara D040, M4 TF-IDF 1-grama + LR (C=300; "LR da regra", H1),
M4b TF-IDF 1-2-gramas + LR (C=100; "LR like-for-like", H2), M5 embeddings MiniLM + SVM (C=10).

Subcomandos (nenhum abre o teste, salvo `avaliar` com a frase exata):
    autoteste   critérios com dados sintéticos (sem ler dados do projeto, salvo os valores CV de referência)
    ensaio      o mesmo código de ponta a ponta com o DEV (treino nas dobras 1-4, "teste" = dobra 0); escreve
                data/teste_a/ensaio/aceitacao.json. A função que lê o teste real levanta erro se for chamada.
    verificar   confere os hashes do manifesto (código, modelos, embeddings, dev) sem tocar no teste [--ensaio]
    congelar    treina no dev completo, verifica a convergência e grava modelos + manifesto (com o hash do código).
                Só corre com a D047 aprovada e se o ensaio tiver passado com exatamente este código.
    avaliar     --abrir-teste --frase "abre o teste": cria o lock (O_EXCL) antes de ler o teste, imprime quantas notícias
                há de cada classe, prevê com os modelos congelados (sem treinar), grava as previsões e chama `medir`.
    medir       só lê predicoes.csv: métricas, IC por bootstrap (notícia e grupo), McNemar + Holm, subconjunto difícil.

O teste só se lê em `_abrir_teste_real`, chamada apenas por `avaliar` depois de o lock existir.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from src.classificar import CLASSES, N_FOLDS, regra_palavras, texto_pre
from src.preprocessar import carregar_dev
from src.subconjunto_dificil import tem_tipo, wilson

SEMENTE = 42
N_BOOT = 2000
RECOLHA = Path("data/recolha")
SPLIT = Path("data/split/split.csv")
EMB = Path("data/embeddings")
PASTA_REAL = Path("data/teste_a")
LOCK_REAL = Path("data/teste_aberto.lock")
FRASE = "abre o teste"
N_DEV = 15005
MODO_ENSAIO = {"ativo": False}

# modelos da D047 (tipo: dummy | regra | svm | lr; rep: tfidf | emb)
MODELOS = [
    dict(id="M0", nome="Maioritária", tipo="dummy"),
    dict(id="M1", nome="Palavras-chave do filtro", tipo="regra"),
    dict(id="M2", nome="TF-IDF 1-2-gramas + SVM (C=3), normal [principal]", tipo="svm", rep="tfidf", ng=2, texto="normal", c=3),
    dict(id="M3", nome="TF-IDF 1-2-gramas + SVM (C=3), máscara D040", tipo="svm", rep="tfidf", ng=2, texto="mascara", c=3),
    dict(id="M4", nome="TF-IDF 1-grama + LR (C=300), normal [LR da regra, H1]", tipo="lr", rep="tfidf", ng=1, texto="normal", c=300),
    dict(id="M4b", nome="TF-IDF 1-2-gramas + LR (C=100), normal [like-for-like, H2]", tipo="lr", rep="tfidf", ng=2, texto="normal", c=100),
    dict(id="M5", nome="Embeddings MiniLM + SVM (C=10), normal", tipo="svm", rep="emb", texto="normal", c=10),
]
IDS = [m["id"] for m in MODELOS]
COMPARACOES = [("K1", "M2", "M1"), ("K2", "M2", "M4"), ("K2b", "M2", "M4b"), ("K3", "M2", "M5"), ("K4", "M2", "M3")]
# expectativas da D047, ponto 6: (referência CV, meia-largura); referência = média por dobra do dev
ESPERADO = {"M0": (0.0937, 0.010), "M1": (0.9283, 0.010), "M2": (0.9550, 0.010), "M3": (0.8798, 0.015),
            "M4": (0.9473, 0.010), "M4b": (0.9491, 0.010), "M5": (0.8035, 0.015)}


class Contexto:
    def __init__(self, modo, pasta):
        self.modo, self.pasta = modo, Path(pasta)
        self.lock = LOCK_REAL if modo == "real" else self.pasta / "teste_aberto.lock"
        self.manifesto = self.pasta / "manifesto.json"
        self.predicoes = self.pasta / "predicoes.csv"


def ctx_real():
    return Contexto("real", PASTA_REAL)


def ctx_ensaio():
    return Contexto("ensaio", PASTA_REAL / "ensaio")


# ------------------------------------------------------------------ hashes, guardas e trava

def sha256_ficheiro(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def sha256_texto(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def hash_codigo():
    """sha256 de todos os ficheiros de src/ carregados neste processo (inclui este script, mesmo a correr como __main__)."""
    raiz, saida = Path.cwd().resolve(), {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f or not str(f).endswith(".py"):
            continue
        try:
            rel = Path(f).resolve().relative_to(raiz)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] == "src":
            saida[rel.as_posix()] = sha256_ficheiro(Path(f))
    return dict(sorted(saida.items()))


def versoes():
    return {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}


def guarda_d047(texto=None):
    t = Path("docs/decisoes.md").read_text() if texto is None else texto
    m = re.search(r"^## D047.*?(?=^## D0\d\d|\Z)", t, flags=re.S | re.M)
    if not m or "Estado: **aprovada**" not in m.group(0):
        raise SystemExit("RECUSADO: não há D047 com 'Estado: **aprovada**' em docs/decisoes.md.")
    return sha256_texto(m.group(0))


def recusar_se_lock(ctx):
    if ctx.lock.exists():
        try:
            estado = json.loads(ctx.lock.read_text()).get("estado", "?")
        except Exception:
            estado = "?"
        raise SystemExit(f"RECUSADO: {ctx.lock} já existe (estado '{estado}'). O teste só se abre uma vez; só o Gonçalo decide "
                         f"se o lock se apaga, e com declaração no diário. Este script não o faz.")


def criar_lock(ctx, extra):
    ctx.lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(ctx.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise SystemExit(f"RECUSADO: {ctx.lock} já existe.")
    with os.fdopen(fd, "w") as f:
        json.dump({"estado": "aberto", "aberto_em": datetime.now(timezone.utc).isoformat(), "modo": ctx.modo, **extra}, f, indent=2)


def atualizar_lock(ctx, **campos):
    d = json.loads(ctx.lock.read_text())
    d.update(campos)
    tmp = ctx.lock.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    os.replace(tmp, ctx.lock)


# ------------------------------------------------------------------ dados

def carregar_embeddings(urls):
    todas = pd.read_csv(EMB / "urls.csv")["url"]
    pos = pd.Series(np.arange(len(todas)), index=todas)
    return np.load(EMB / "normal.npy")[pos[list(urls)].to_numpy()]


def dados_dev_real():
    df = carregar_dev(RECOLHA, SPLIT)
    if len(df) != N_DEV:
        raise SystemExit(f"dev com {len(df)} notícias, esperava {N_DEV}")
    return df


def dados_ensaio():
    """Dev: treino = dobras 1-4, pseudo-teste = dobra 0 (as dobras de src/classificar.py)."""
    df = carregar_dev(RECOLHA, SPLIT)
    y = df["tipo"].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(df, y, df["grupo"]))
    tr, va = folds[0]
    assert len(df) == N_DEV and (len(tr), len(va)) == (12004, 3001)
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True), va


def _abrir_teste_real(recolha=RECOLHA, split=SPLIT):
    """ÚNICO sítio que lê as linhas do teste de A. Só `avaliar` a chama, depois de o lock existir."""
    if MODO_ENSAIO["ativo"]:
        raise RuntimeError("o ensaio nunca lê o teste real")
    s = pd.read_csv(split, keep_default_na=False, low_memory=False, usecols=["url", "tipo", "grupo", "para_classificacao", "a"])
    s = s[(s["para_classificacao"].astype(str) == "True") & (s["a"] == "teste")].reset_index(drop=True)
    t = pd.read_json(recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    out = s.merge(t, on="url", how="left").dropna(subset=["texto"]).reset_index(drop=True)
    if len(out) != len(s):
        print(f"ATENÇÃO: {len(s) - len(out)} notícias do teste sem texto ficam de fora ({len(s)} no split, {len(out)} avaliadas)", flush=True)
    return out


def verificar_disjuntos(treino, alvo):
    comuns = set(treino["url"]) & set(alvo["url"])
    if comuns:
        raise SystemExit(f"ABORTADO: {len(comuns)} URLs em treino e teste.")
    gcomuns = set(treino["grupo"]) & set(alvo["grupo"])
    if gcomuns:
        raise SystemExit(f"ABORTADO: {len(gcomuns)} grupos de quase-duplicados em treino e teste.")


# ------------------------------------------------------------------ treino (congelar) e previsão

def construir_vec(ng):
    return TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=3, sublinear_tf=True,
                           ngram_range=(1, ng), max_features=300000 if ng == 2 else None)


def treinar_um(m, docs, emb, y):
    """Devolve (objeto a gravar | None, n_iter, max_iter)."""
    if m["tipo"] == "dummy":
        return {"clf": DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)}, None, None
    if m["tipo"] == "regra":
        return None, None, None
    vec, X = None, emb
    if m["rep"] == "tfidf":
        vec = construir_vec(m["ng"])
        X = vec.fit_transform(docs[m["texto"]])
    clf = LinearSVC(C=m["c"], random_state=SEMENTE) if m["tipo"] == "svm" else LogisticRegression(C=m["c"], max_iter=300)
    clf.fit(X, y)
    ni, mi = int(np.max(clf.n_iter_)), int(clf.max_iter)
    if ni >= mi:
        raise SystemExit(f"ABORTADO: {m['id']} não convergiu ({ni}/{mi} iterações); a D047 proíbe congelar um modelo que não convirja.")
    return {"vec": vec, "clf": clf}, ni, mi


def congelar(ctx, df, emb):
    """Treina os 7 modelos em `df`, grava-os em <pasta>/modelos/ e escreve o manifesto. Não lê o teste."""
    d047 = guarda_d047() if ctx.modo == "real" else sha256_texto("ensaio")
    y = df["tipo"].to_numpy()
    (ctx.pasta / "modelos").mkdir(parents=True, exist_ok=True)
    docs = {t: texto_pre(df, t) for t in ("normal", "mascara")}
    meta = {}
    for m in MODELOS:
        t0 = time.time()
        obj, ni, mi = treinar_um(m, docs, emb, y)
        ficheiro = None
        if obj is not None:
            ficheiro = f"{m['id']}.joblib"
            joblib.dump({"id": m["id"], **obj}, ctx.pasta / "modelos" / ficheiro)
        meta[m["id"]] = {"nome": m["nome"], "ficheiro": ficheiro, "n_iter": ni, "max_iter": mi,
                         "sha256": sha256_ficheiro(ctx.pasta / "modelos" / ficheiro) if ficheiro else None}
        print(f"  {m['id']:4} {m['nome'][:62]:62} treinado em {time.time() - t0:5.1f}s" + (f"  n_iter {ni}/{mi}" if ni else ""), flush=True)
    man = {"versao": 1, "modo": ctx.modo, "criado_em": datetime.now(timezone.utc).isoformat(), "decisao": "D047", "d047_sha256": d047,
           "codigo": hash_codigo(), "modelos": meta,
           "treino": {"n": len(df), "sha256_urls": sha256_texto("\n".join(df["url"])), "sha256_rotulos": sha256_texto("\n".join(y))},
           "embeddings": {"normal.npy": sha256_ficheiro(EMB / "normal.npy"), "urls.csv": sha256_ficheiro(EMB / "urls.csv")},
           "versoes": versoes(), "sementes": {"svm": SEMENTE, "bootstrap": SEMENTE}}
    ctx.manifesto.write_text(json.dumps(man, indent=2, ensure_ascii=False))
    print(f"manifesto gravado em {ctx.manifesto} (sha256 {sha256_ficheiro(ctx.manifesto)})", flush=True)
    return man


def comparar_codigo(esperado, atual):
    erros = []
    for k in sorted(set(esperado) | set(atual)):
        if esperado.get(k) != atual.get(k):
            erros.append(f"código: {k} {'ausente no manifesto' if k not in esperado else 'ausente agora' if k not in atual else 'mudou'}")
    return erros


def verificar_manifesto(ctx, df_treino):
    if not ctx.manifesto.exists():
        return [f"não existe {ctx.manifesto}"]
    man = json.loads(ctx.manifesto.read_text())
    erros = comparar_codigo(man["codigo"], hash_codigo())
    for i, meta in man["modelos"].items():
        if meta["ficheiro"]:
            p = ctx.pasta / "modelos" / meta["ficheiro"]
            if not p.exists() or sha256_ficheiro(p) != meta["sha256"]:
                erros.append(f"modelo {i}: ficheiro ausente ou hash diferente")
    for nome, h in man["embeddings"].items():
        if sha256_ficheiro(EMB / nome) != h:
            erros.append(f"embeddings: {nome} mudou")
    if df_treino is not None:
        t = man["treino"]
        if (len(df_treino), sha256_texto("\n".join(df_treino["url"])), sha256_texto("\n".join(df_treino["tipo"]))) != (t["n"], t["sha256_urls"], t["sha256_rotulos"]):
            erros.append("treino: a lista de URLs ou rótulos do dev já não é a do congelamento")
    if man["versoes"] != versoes():
        erros.append(f"versões das bibliotecas diferentes: {man['versoes']} contra {versoes()}")
    return erros


def prever(ctx, df, emb):
    carregados = {}
    for i, meta in json.loads(ctx.manifesto.read_text())["modelos"].items():
        if meta["ficheiro"]:
            carregados[i] = joblib.load(ctx.pasta / "modelos" / meta["ficheiro"])
    docs, saida = {}, {}
    for m in MODELOS:
        i = m["id"]
        if m["tipo"] == "regra":
            saida[i] = np.asarray(regra_palavras(df["texto"]))
        elif m["tipo"] == "dummy":
            saida[i] = carregados[i]["clf"].predict(np.zeros((len(df), 1)))
        else:
            if m["rep"] == "tfidf":
                if m["texto"] not in docs:
                    docs[m["texto"]] = texto_pre(df, m["texto"])
                X = carregados[i]["vec"].transform(docs[m["texto"]])
            else:
                X = emb
            saida[i] = carregados[i]["clf"].predict(X)
    return saida


def preflight_corpus(split=SPLIT, emb=EMB, recolha=RECOLHA):
    """Antes do lock: todas as notícias para classificação (dev e teste juntos, sem distinguir) têm embeddings e texto?
    Lê só as colunas `url` e `para_classificacao` (nunca `a` nem `tipo`), para não gastar o teste num erro evitável."""
    s = pd.read_csv(split, keep_default_na=False, low_memory=False, usecols=["url", "para_classificacao"])
    urls = set(s.loc[s["para_classificacao"].astype(str) == "True", "url"])
    erros = []
    sem_emb = urls - set(pd.read_csv(emb / "urls.csv")["url"])
    if sem_emb:
        erros.append(f"{len(sem_emb)} URLs para classificação sem embeddings")
    t = pd.read_json(recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    sem_texto = urls - set(t.loc[t["texto"].notna(), "url"])
    if sem_texto:
        erros.append(f"{len(sem_texto)} URLs para classificação sem texto")
    return erros


def avaliar(ctx, treino_fn, alvo_fn, emb_fn, preflight_fn=None):
    """Núcleo comum ao real e ao ensaio. treino_fn() e preflight_fn() não leem o teste; alvo_fn() só se chama depois de o lock existir."""
    recusar_se_lock(ctx)
    treino = treino_fn()
    erros = verificar_manifesto(ctx, treino) + (preflight_fn() if preflight_fn else [])
    if erros:
        raise SystemExit("RECUSADO (antes do lock):\n  " + "\n  ".join(erros))
    man = json.loads(ctx.manifesto.read_text())
    criar_lock(ctx, {"manifesto_sha256": sha256_ficheiro(ctx.manifesto), "codigo_sha256": sha256_texto(json.dumps(man["codigo"], sort_keys=True))})
    try:
        # ---- a partir daqui lê-se o alvo ----
        alvo = alvo_fn()
        verificar_disjuntos(treino, alvo)
        cont = alvo["tipo"].value_counts().reindex(CLASSES).fillna(0).astype(int)
        if int(cont.sum()) != len(alvo):
            raise SystemExit("ABORTADO: há notícias com um tipo fora das 5 classes")
        cont.rename("n").rename_axis("classe").reset_index().to_csv(ctx.pasta / "contagens_classe.csv", index=False)
        print(f"\nNOTÍCIAS NO {'TESTE' if ctx.modo == 'real' else 'PSEUDO-TESTE (ensaio)'}: {len(alvo)}", flush=True)
        for c in CLASSES:
            print(f"   {c:14} {int(cont[c]):5}  ({cont[c] / len(alvo):.1%})", flush=True)
        prev = prever(ctx, alvo, emb_fn(alvo))
        P = pd.DataFrame({"url": alvo["url"], "grupo": alvo["grupo"], "y_true": alvo["tipo"], **{i: prev[i] for i in IDS},
                          "sem_tipo_corpo": [not tem_tipo(t) for t in alvo["texto"]]})
        P.to_csv(ctx.predicoes, index=False)
    except BaseException as e:  # o lock fica (o teste já foi aberto), mas regista-se porquê
        atualizar_lock(ctx, estado="falhou_apos_abrir", erro=f"{type(e).__name__}: {e}"[:500])
        raise
    atualizar_lock(ctx, estado="concluido", predicoes_sha256=sha256_ficheiro(ctx.predicoes), n_alvo=len(alvo), concluido_em=datetime.now(timezone.utc).isoformat())
    print(f"previsões gravadas em {ctx.predicoes}; lock {ctx.lock} marcado 'concluido'", flush=True)
    return medir(ctx)


# ------------------------------------------------------------------ medidas

def stats_de_cm(cm):
    """cm (B, 25) com linhas = classe verdadeira, colunas = prevista. Devolve F1, precisão e revocação por classe, F1-macro e exatidão."""
    c = np.asarray(cm, dtype=float).reshape(-1, 5, 5)
    tp = np.einsum("bii->bi", c)
    fn, fp = c.sum(2) - tp, c.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    prec = np.where(tp + fp > 0, tp / np.where(tp + fp > 0, tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.where(tp + fn > 0, tp + fn, 1), 0.0)
    return {"f1": f1, "prec": prec, "rec": rec, "f1m": f1.mean(1), "acc": tp.sum(1) / c.sum((1, 2))}


def cm_vetor(y, p):
    return np.bincount(y * 5 + p, minlength=25)


def bootstrap(y, preds, grupos, n_boot=N_BOOT, semente=SEMENTE):
    """Bootstrap de grupos (grupos = arange(n) dá o bootstrap de notícias). Os mesmos pesos para todos os modelos (emparelhado)."""
    g = pd.factorize(np.asarray(grupos))[0]
    G = int(g.max()) + 1
    rng = np.random.default_rng(semente)
    W = np.empty((n_boot, G))
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, G, G), minlength=G)
    saida = {}
    for i, p in preds.items():
        cmg = np.zeros((G, 25))
        np.add.at(cmg, (g, y * 5 + p), 1)
        saida[i] = stats_de_cm(W @ cmg)
    return saida


def ic(v):
    return np.percentile(v, [2.5, 97.5], axis=0)


def mcnemar_exato(ok_a, ok_b):
    n_ab, n_ba = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    n = n_ab + n_ba
    return n_ab, n_ba, (1.0 if n == 0 else float(binomtest(min(n_ab, n_ba), n, 0.5, alternative="two-sided").pvalue))


def holm(p):
    p = np.asarray(p, dtype=float)
    m, aj, corrido = len(p), np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        corrido = max(corrido, min(1.0, (m - r) * p[i]))
        aj[i] = corrido
    return aj


def md_tabela(cab, linhas):
    return "| " + " | ".join(cab) + " |\n|" + "---|" * len(cab) + "\n" + "\n".join("| " + " | ".join(str(c) for c in l) + " |" for l in linhas) + "\n"


def f4(x):
    return f"{x:.4f}"


def com_ic(est, lo, hi):
    return f"{est:.4f} [{lo:.4f}; {hi:.4f}]"


def medir(ctx):
    """Só lê predicoes.csv (e confirma o seu sha256 no lock, se houver lock)."""
    if ctx.lock.exists():
        h = json.loads(ctx.lock.read_text()).get("predicoes_sha256")
        if h and h != sha256_ficheiro(ctx.predicoes):
            raise SystemExit("RECUSADO: predicoes.csv mudou depois de gravado (sha256 diferente do do lock).")
    P = pd.read_csv(ctx.predicoes, keep_default_na=False)
    ids = [i for i in IDS if i in P.columns]
    y = np.array([CLASSES.index(v) for v in P["y_true"]])
    preds = {i: np.array([CLASSES.index(v) for v in P[i]]) for i in ids}
    n = len(y)
    pont = {i: stats_de_cm(cm_vetor(y, p)[None, :]) for i, p in preds.items()}
    bn = bootstrap(y, preds, np.arange(n))
    bg = bootstrap(y, preds, P["grupo"].to_numpy())
    nome = {m["id"]: m["nome"] for m in MODELOS}
    sufixo = "teste" if ctx.modo == "real" else "pseudo-teste (ensaio)"

    # tabela global e por classe
    glob, porc, conf = [], [], []
    for i in ids:
        s, sn, sg = pont[i], bn[i], bg[i]
        l = {"id": i, "modelo": nome[i], "n": n}
        for k, rot in (("f1m", "f1_macro"), ("acc", "exatidao")):
            (lo, hi), (lg, hg) = ic(sn[k]), ic(sg[k])
            l.update({rot: round(float(s[k][0]), 4), f"{rot}_ic_lo": round(float(lo), 4), f"{rot}_ic_hi": round(float(hi), 4),
                      f"{rot}_icgrupo_lo": round(float(lg), 4), f"{rot}_icgrupo_hi": round(float(hg), 4)})
        glob.append(l)
        (lo, hi), (lg, hg) = ic(sn["f1"]), ic(sg["f1"])
        for j, c in enumerate(CLASSES):
            porc.append({"id": i, "classe": c, "n_verdadeiro": int((y == j).sum()), "precisao": round(float(s["prec"][0, j]), 4),
                         "revocacao": round(float(s["rec"][0, j]), 4), "f1": round(float(s["f1"][0, j]), 4),
                         "f1_ic_lo": round(float(lo[j]), 4), "f1_ic_hi": round(float(hi[j]), 4),
                         "f1_icgrupo_lo": round(float(lg[j]), 4), "f1_icgrupo_hi": round(float(hg[j]), 4)})
        cm = cm_vetor(y, preds[i]).reshape(5, 5)
        for a, ca in enumerate(CLASSES):
            for b, cb in enumerate(CLASSES):
                conf.append({"id": i, "real": ca, "previsto": cb, "n": int(cm[a, b]), "fracao_da_linha": round(float(cm[a, b] / max(cm[a].sum(), 1)), 4)})
    G, PC, CF = pd.DataFrame(glob), pd.DataFrame(porc), pd.DataFrame(conf)
    G.to_csv(ctx.pasta / "metricas.csv", index=False)
    PC.to_csv(ctx.pasta / "metricas_por_classe.csv", index=False)
    CF.to_csv(ctx.pasta / "matrizes_confusao.csv", index=False)

    # comparações emparelhadas (K1..K4, K2b) com McNemar exato e Holm
    comp = []
    for k, a, b in COMPARACOES:
        if a not in preds or b not in preds:
            continue
        n_ab, n_ba, p = mcnemar_exato(preds[a] == y, preds[b] == y)
        d_pont = float(pont[a]["f1m"][0] - pont[b]["f1m"][0])
        (lo, hi), (lg, hg) = ic(bn[a]["f1m"] - bn[b]["f1m"]), ic(bg[a]["f1m"] - bg[b]["f1m"])
        comp.append({"comparacao": k, "a": a, "b": b, "a_certo_b_errado": n_ab, "a_errado_b_certo": n_ba, "p_bruto": p,
                     "delta_f1_macro": round(d_pont, 4), "delta_ic_lo": round(float(lo), 4), "delta_ic_hi": round(float(hi), 4),
                     "delta_icgrupo_lo": round(float(lg), 4), "delta_icgrupo_hi": round(float(hg), 4)})
    C = pd.DataFrame(comp)
    C["p_holm"] = holm(C["p_bruto"].to_numpy())
    C.to_csv(ctx.pasta / "comparacoes.csv", index=False)

    # subconjunto difícil (D043): exatidão com Wilson
    sub = []
    for i in [x for x in ("M2", "M3") if x in preds]:
        for nome_s, m in (("corpo sem expressão de tipo", P["sem_tipo_corpo"].astype(str) == "True"), ("restantes", P["sem_tipo_corpo"].astype(str) != "True")):
            m = m.to_numpy()
            if m.sum() == 0:
                continue
            k = int((preds[i][m] == y[m]).sum())
            lo, hi = wilson(k, int(m.sum()))
            sub.append({"id": i, "subconjunto": nome_s, "n": int(m.sum()), "exatidao": round(k / int(m.sum()), 4), "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4)})
    S = pd.DataFrame(sub)
    S.to_csv(ctx.pasta / "subconjunto_dificil.csv", index=False)

    # expectativas (D047, ponto 6)
    exp = []
    for i in ids:
        c0, mw = ESPERADO[i]
        f = float(pont[i]["f1m"][0])
        exp.append({"id": i, "referencia_cv": c0, "intervalo_lo": round(c0 - mw, 4), "intervalo_hi": round(c0 + mw, 4), "f1_macro_teste": round(f, 4),
                    "dif_para_cv": round(f - c0, 4), "dentro_da_expectativa": "sim" if abs(f - c0) <= mw + 1e-12 else "FORA"})
    E = pd.DataFrame(exp)
    E.to_csv(ctx.pasta / "expectativas.csv", index=False)

    # resultado.md
    cont = P["y_true"].value_counts().reindex(CLASSES).fillna(0).astype(int)
    md = [f"# Resultado no {sufixo} (D047)\n",
          f"Gerado por `python -m src.teste_a medir`. {n} notícias. IC95 por bootstrap de notícias ({N_BOOT} réplicas, semente {SEMENTE}); "
          "entre parênteses retos o IC por grupo de quase-duplicados. Nada foi alterado depois de ver o resultado; se cair fora das expectativas, "
          "reporta-se como está (D047, ponto 6).\n",
          "## Notícias por classe\n", md_tabela(["classe", "n"], [(c, int(cont[c])) for c in CLASSES]),
          "## F1-macro e exatidão\n",
          md_tabela(["id", "modelo", "F1-macro [IC notícias]", "[IC grupos]", "exatidão [IC notícias]"],
                    [(r.id, r.modelo, com_ic(r.f1_macro, r.f1_macro_ic_lo, r.f1_macro_ic_hi), f"[{r.f1_macro_icgrupo_lo:.4f}; {r.f1_macro_icgrupo_hi:.4f}]",
                      com_ic(r.exatidao, r.exatidao_ic_lo, r.exatidao_ic_hi)) for r in G.itertuples()]),
          "## Expectativas da D047 (referência CV do dev)\n",
          md_tabela(["id", "referência CV", "intervalo", "F1-macro teste", "diferença", "dentro?"],
                    [(r.id, f4(r.referencia_cv), f"{f4(r.intervalo_lo)} a {f4(r.intervalo_hi)}", f4(r.f1_macro_teste), f"{r.dif_para_cv:+.4f}", r.dentro_da_expectativa) for r in E.itertuples()]),
          "## F1 por classe [IC notícias]\n",
          md_tabela(["id"] + CLASSES, [[i] + [com_ic(r.f1, r.f1_ic_lo, r.f1_ic_hi) for r in PC[PC.id == i].itertuples()] for i in ids]),
          "## Precisão e revocação por classe (pontuais)\n",
          md_tabela(["id"] + CLASSES, [[i] + [f"P {r.precisao:.3f} / R {r.revocacao:.3f}" for r in PC[PC.id == i].itertuples()] for i in ids]),
          "## Comparações emparelhadas contra o M2 (McNemar exato bilateral, Holm sobre " + str(len(C)) + ")\n",
          md_tabela(["comparação", "a certo, b errado", "a errado, b certo", "p bruto", "p Holm", "ΔF1-macro [IC notícias]", "[IC grupos]"],
                    [(r.comparacao + f" ({r.a} contra {r.b})", r.a_certo_b_errado, r.a_errado_b_certo, f"{r.p_bruto:.4g}", f"{r.p_holm:.4g}",
                      com_ic(r.delta_f1_macro, r.delta_ic_lo, r.delta_ic_hi), f"[{r.delta_icgrupo_lo:+.4f}; {r.delta_icgrupo_hi:+.4f}]") for r in C.itertuples()]),
          "## Subconjunto difícil (D043): exatidão com IC de Wilson\n",
          md_tabela(["id", "subconjunto", "n", "exatidão", "Wilson 95%"], [(r.id, r.subconjunto, r.n, f4(r.exatidao), f"[{f4(r.wilson_lo)}; {f4(r.wilson_hi)}]") for r in S.itertuples()]),
          "## Matrizes de confusão (M2 e M3; linhas = real, colunas = previsto)\n"]
    for i in [x for x in ("M2", "M3") if x in ids]:
        cm = cm_vetor(y, preds[i]).reshape(5, 5)
        md.append(f"**{i}**\n\n" + md_tabela(["real \\ previsto"] + CLASSES, [[CLASSES[a]] + [int(v) for v in cm[a]] for a in range(5)]))
    (ctx.pasta / "resultado.md").write_text("\n".join(md))
    print(f"medidas gravadas em {ctx.pasta} (resultado.md, metricas*.csv, comparacoes.csv, ...)", flush=True)
    return {"G": G, "PC": PC, "C": C, "S": S, "E": E}


# ------------------------------------------------------------------ critérios de aceitação

class Criterios:
    def __init__(self):
        self.lista = []

    def ok(self, nome, cond, detalhe=""):
        self.lista.append({"criterio": nome, "passou": bool(cond), "detalhe": str(detalhe)})
        print(f"  [{'PASSOU' if cond else 'FALHOU'}] {nome}" + (f" — {detalhe}" if detalhe else ""), flush=True)

    def recusa(self, nome, fn):
        try:
            fn()
        except SystemExit as e:
            self.ok(nome, True, f"recusou: {str(e)[:110]}")
        except Exception as e:  # pragma: no cover
            self.ok(nome, False, f"erro inesperado: {type(e).__name__}: {e}")
        else:
            self.ok(nome, False, "não recusou")

    @property
    def passou(self):
        return all(c["passou"] for c in self.lista)


def autoteste(cr):
    print("\nAUTOTESTE (dados sintéticos):", flush=True)
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(0)
    # S1: matriz de confusão conhecida, calculada à mão
    cm = np.zeros((5, 5), dtype=int)
    cm[0] = [8, 2, 0, 0, 0]; cm[1] = [1, 9, 0, 0, 0]; cm[2] = [0, 0, 10, 0, 0]; cm[3] = [0, 0, 0, 5, 5]; cm[4] = [0, 0, 0, 0, 10]
    s = stats_de_cm(cm.reshape(1, 25))
    f1_mao = [2 * 8 / (2 * 8 + 1 + 2), 2 * 9 / (2 * 9 + 2 + 1), 1.0, 2 * 5 / (2 * 5 + 0 + 5), 2 * 10 / (2 * 10 + 5 + 0)]
    cr.ok("S1 F1 por classe e exatidão numa matriz de confusão conhecida (à mão)", np.allclose(s["f1"][0], f1_mao) and abs(s["acc"][0] - 42 / 50) < 1e-12 and abs(s["f1m"][0] - np.mean(f1_mao)) < 1e-12)
    y = rng.integers(0, 5, 3000); p = np.where(rng.random(3000) < 0.8, y, rng.integers(0, 5, 3000))
    s = stats_de_cm(cm_vetor(y, p)[None, :])
    cr.ok("S1b F1 por classe, F1-macro e exatidão iguais aos do scikit-learn (3 000 previsões aleatórias)",
          np.allclose(s["f1"][0], f1_score(y, p, average=None, labels=range(5))) and abs(s["f1m"][0] - f1_score(y, p, average="macro", labels=range(5))) < 1e-12 and abs(s["acc"][0] - accuracy_score(y, p)) < 1e-12)
    # S2: McNemar exato contra o cálculo à mão
    def exato(b, c):
        n = b + c
        return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    casos = [(10, 2), (0, 0), (5, 5), (30, 12), (1, 0)]
    obt = [mcnemar_exato(np.array([True] * b + [False] * c + [True] * 7), np.array([False] * b + [True] * c + [True] * 7))[2] for b, c in casos]
    cr.ok("S2 McNemar exato igual ao cálculo à mão (por exemplo 10 contra 2: p = 158/4096)", all(abs(o - exato(*c)) < 1e-12 for o, c in zip(obt, casos)) and abs(obt[0] - 158 / 4096) < 1e-12, [round(o, 6) for o in obt])
    # S3: Holm contra um exemplo conhecido
    cr.ok("S3 Holm igual a exemplos feitos à mão ([0,01; 0,04; 0,03; 0,005] dá [0,03; 0,06; 0,06; 0,02]; [0,5; 0,8] dá [1; 1] por monotonia)",
          np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]) and np.allclose(holm([0.5, 0.8]), [1.0, 1.0]) and np.allclose(holm([0.001]), [0.001]))
    # S4: Wilson contra valores conhecidos
    lo, hi = wilson(50, 100)
    lo2, hi2 = wilson(1062, 1181)
    cr.ok("S4 Wilson: (50, 100) dá [0,4038; 0,5962]; (1062, 1181) dá o IC da D043 [0,881; 0,915]", abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3 and abs(lo2 - 0.881) < 2e-3 and abs(hi2 - 0.915) < 2e-3, f"{lo:.4f} {hi:.4f} | {lo2:.4f} {hi2:.4f}")
    # S5: bootstrap determinístico e igual a uma implementação direta com scikit-learn (mesma semente)
    n = 400
    y5 = rng.integers(0, 5, n); p5 = np.where(rng.random(n) < 0.7, y5, rng.integers(0, 5, n))
    a, b = bootstrap(y5, {"x": p5}, np.arange(n), n_boot=50), bootstrap(y5, {"x": p5}, np.arange(n), n_boot=50)
    cr.ok("S5a bootstrap determinístico com a mesma semente", np.array_equal(a["x"]["f1m"], b["x"]["f1m"]) and np.array_equal(a["x"]["f1"], b["x"]["f1"]))
    r = np.random.default_rng(SEMENTE)
    direto = np.array([f1_score(y5[i], p5[i], average="macro", labels=range(5), zero_division=0) for i in (r.integers(0, n, n) for _ in range(50))])
    cr.ok("S5b bootstrap por notícia igual à implementação direta (scikit-learn, mesmas réplicas)", np.allclose(a["x"]["f1m"], direto, atol=1e-12))
    # S6: bootstrap por grupo igual ao cálculo explícito com os membros dos grupos sorteados
    g = rng.integers(0, 60, n)
    rg = bootstrap(y5, {"x": p5}, g, n_boot=5)
    gi = pd.factorize(g)[0]; G = gi.max() + 1
    r = np.random.default_rng(SEMENTE)
    ok = True
    for b_ in range(5):
        sorteio = r.integers(0, G, G)
        idx = np.concatenate([np.flatnonzero(gi == k) for k in sorteio])
        ok &= abs(f1_score(y5[idx], p5[idx], average="macro", labels=range(5), zero_division=0) - rg["x"]["f1m"][b_]) < 1e-12
    cr.ok("S6 bootstrap por grupo igual ao cálculo explícito (concatenar os membros dos grupos sorteados)", ok)
    # S7: trava
    with tempfile.TemporaryDirectory() as td:
        c = Contexto("ensaio", Path(td))
        criar_lock(c, {})
        cr.recusa("S7a segundo criar_lock (O_EXCL) é recusado", lambda: criar_lock(c, {}))
        cr.recusa("S7b recusar_se_lock recusa com o lock no estado 'aberto' (programa que falhou depois de abrir)", lambda: recusar_se_lock(c))
        atualizar_lock(c, estado="concluido")
        cr.recusa("S7c recusar_se_lock recusa com o lock 'concluido'", lambda: recusar_se_lock(c))
    # S8: manifesto e disjunção
    cod = {"src/a.py": "1", "src/b.py": "2"}
    cr.ok("S8a comparar_codigo deteta ficheiro alterado, em falta e a mais", len(comparar_codigo(cod, {"src/a.py": "1", "src/b.py": "9"})) == 1 and len(comparar_codigo(cod, {"src/a.py": "1"})) == 1 and len(comparar_codigo(cod, {**cod, "src/c.py": "3"})) == 1 and comparar_codigo(cod, dict(cod)) == [])
    tr = pd.DataFrame({"url": ["u1", "u2"], "grupo": [1, 2]})
    cr.recusa("S8b URLs comuns a treino e teste abortam", lambda: verificar_disjuntos(tr, pd.DataFrame({"url": ["u2", "u3"], "grupo": [7, 8]})))
    cr.recusa("S8c grupos comuns a treino e teste abortam", lambda: verificar_disjuntos(tr, pd.DataFrame({"url": ["u3"], "grupo": [2]})))
    verificar_disjuntos(tr, pd.DataFrame({"url": ["u3"], "grupo": [9]}))
    cr.ok("S8d treino e teste disjuntos não abortam", True)
    # S9: guarda da D047
    cr.recusa("S9a guarda_d047 recusa sem D047 aprovada", lambda: guarda_d047("## D047 — x\n- Estado: **proposta**\n"))
    cr.ok("S9b guarda_d047 aceita uma D047 aprovada", len(guarda_d047("## D047 — x\n- Estado: **aprovada**\n")) == 64)
    # S10: as referências CV das expectativas coincidem com os ficheiros de origem
    cv = pd.read_csv("data/classificacao/cv_resultados.csv"); d40 = pd.read_csv("data/classificacao_d040/cv_resultados.csv"); ext = pd.read_csv("data/classificacao_grelha/cv_extensao.csv")
    ref = {"M0": cv[(cv.modelo == "Maioritária")].f1_macro.iloc[0], "M1": cv[(cv.modelo == "Palavras-chave")].f1_macro.iloc[0],
           "M2": cv[(cv.representacao == "TF-IDF 2-gramas") & (cv.texto == "normal") & (cv.modelo == "SVM linear") & (cv.hiperparametro == "C=3.0")].f1_macro.iloc[0],
           "M3": d40[(d40.representacao == "TF-IDF 2-gramas") & (d40.texto == "mascara") & (d40.modelo == "SVM linear") & (d40.hiperparametro == "C=3.0")].f1_macro.iloc[0],
           "M4": ext[(ext.rep == "TF-IDF 1-grama") & (ext.texto == "normal") & (ext.modelo == "LogReg") & (ext.hiperparametro == "C=300")].f1_macro.iloc[0],
           "M4b": ext[(ext.rep == "TF-IDF 2-gramas") & (ext.texto == "normal") & (ext.modelo == "LogReg") & (ext.hiperparametro == "C=100")].f1_macro.iloc[0],
           "M5": ext[(ext.rep == "embeddings") & (ext.texto == "normal") & (ext.modelo == "SVM linear") & (ext.hiperparametro == "C=10")].f1_macro.iloc[0]}
    cr.ok("S10 as referências CV de ESPERADO são as dos ficheiros (cv_resultados, d040, cv_extensao)", all(abs(ref[i] - ESPERADO[i][0]) < 5e-5 for i in IDS), {i: float(ref[i]) for i in IDS})
    # S11: a função que lê o teste real recusa-se no modo de ensaio
    ant = MODO_ENSAIO["ativo"]; MODO_ENSAIO["ativo"] = True
    try:
        cr.recusa("S11 _abrir_teste_real levanta erro no modo de ensaio", _chama_abrir)
    finally:
        MODO_ENSAIO["ativo"] = ant
    # S15: o pré-voo (antes do lock) deteta URLs sem embeddings ou sem texto; ficheiros sintéticos, nada do projeto
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd.DataFrame({"url": ["a", "b", "c", "d"], "para_classificacao": [True, True, True, False]}).to_csv(td / "split.csv", index=False)
        (td / "emb").mkdir()
        pd.DataFrame({"url": ["a", "b"]}).to_csv(td / "emb" / "urls.csv", index=False)
        pd.DataFrame({"url": ["a", "b", "c", "d"], "texto": ["x", None, "z", None]}).to_json(td / "noticias.jsonl", orient="records", lines=True)
        e = preflight_corpus(td / "split.csv", td / "emb", td)
        cr.ok("S15a o pré-voo deteta 1 URL sem embeddings ('c') e 1 sem texto ('b'); ignora o que não é para classificação ('d')", len(e) == 2 and "1 URLs para classificação sem embeddings" in e[0] and "1 URLs para classificação sem texto" in e[1], e)
        pd.DataFrame({"url": ["a", "b", "c"]}).to_csv(td / "emb" / "urls.csv", index=False)
        pd.DataFrame({"url": ["a", "b", "c", "d"], "texto": ["x", "y", "z", None]}).to_json(td / "noticias.jsonl", orient="records", lines=True)
        cr.ok("S15b o pré-voo não dá erros quando tudo existe", preflight_corpus(td / "split.csv", td / "emb", td) == [])
    # S12-S14: as guardas das versões reais (nada disto lê dados nem treina: recusam logo à entrada)
    cr.recusa("S12a avaliar_real sem --abrir-teste é recusado", lambda: avaliar_real(False, FRASE))
    cr.recusa("S12b avaliar_real com a frase errada ('Abre o teste', 'abre o teste ', 'abre') é recusado",
              lambda: [avaliar_real(True, f) for f in ("Abre o teste", "abre o teste ", "abre")])
    with tempfile.TemporaryDirectory() as td:
        cr.recusa("S13a congelar_real recusa sem a aceitação do ensaio", lambda: congelar_real(Path(td)))
        (Path(td) / "aceitacao.json").write_text(json.dumps({"passou": False, "codigo": hash_codigo()}))
        cr.recusa("S13b congelar_real recusa se o ensaio não passou", lambda: congelar_real(Path(td)))
        (Path(td) / "aceitacao.json").write_text(json.dumps({"passou": True, "codigo": {**hash_codigo(), "src/teste_a.py": "0" * 64}}))
        cr.recusa("S14 congelar_real recusa se o código mudou depois do ensaio que passou", lambda: congelar_real(Path(td)))


def _chama_abrir():
    try:
        _abrir_teste_real()
    except RuntimeError as e:
        raise SystemExit(f"RuntimeError: {e}")


def referencia_dobra0(va, y_alvo):
    """Previsões e F1-macro da dobra 0 da CV guardada, por modelo (y_alvo = rótulos do pseudo-teste, alinhados com va)."""
    def f1(prev):
        return float(stats_de_cm(cm_vetor(np.array([CLASSES.index(v) for v in y_alvo]), np.array([CLASSES.index(v) for v in prev]))[None, :])["f1m"][0])
    ref = {}
    for i, pasta, chave in [("M0", "data/classificacao", "baseline|normal|Maioritária|-"), ("M1", "data/classificacao", "baseline|normal|Palavras-chave|-"),
                            ("M2", "data/classificacao", "TF-IDF 2-gramas|normal|SVM linear|C=3.0"), ("M3", "data/classificacao_d040", "TF-IDF 2-gramas|mascara|SVM linear|C=3.0")]:
        idx, prev = pd.read_pickle(f"{pasta}/cv_oof.pkl")[chave]
        assert np.array_equal(idx[:3001], va), "a dobra 0 guardada não é a recalculada"
        ref[i] = (f1(prev[:3001]), np.asarray(prev[:3001]))
    for i, bloco, chave in [("M4", "tfidf1_normal", "TF-IDF 1-grama|normal|LogReg|C=300"), ("M4b", "tfidf2_normal", "TF-IDF 2-gramas|normal|LogReg|C=100"),
                            ("M5", "emb_normal", "embeddings|normal|SVM linear|C=10")]:
        idx, prev = pd.read_pickle(f"data/classificacao_grelha/blocos/{bloco}.pkl")[chave]["dobras"][0]
        assert np.array_equal(idx, va), "a dobra 0 guardada não é a recalculada"
        ref[i] = (f1(prev), np.asarray(prev))
    return ref


def listar(pasta, excluir):
    return sorted(str(p) for p in Path(pasta).rglob("*") if p.is_file() and excluir not in p.parts)


def escrever_aceitacao(ctx, cr):
    acc = {"passou": cr.passou, "data": datetime.now(timezone.utc).isoformat(), "codigo": hash_codigo(), "criterios": cr.lista}
    (ctx.pasta / "aceitacao.json").write_text(json.dumps(acc, indent=2, ensure_ascii=False))
    (ctx.pasta / "aceitacao.md").write_text("# Critérios de aceitação (autoteste + ensaio no dev)\n\n" + f"Resultado: **{'TUDO PASSOU' if cr.passou else 'HÁ FALHAS'}** ({sum(c['passou'] for c in cr.lista)} de {len(cr.lista)}).\n\n"
                                            + md_tabela(["critério", "resultado", "detalhe"], [(c["criterio"], "PASSOU" if c["passou"] else "FALHOU", c["detalhe"][:200]) for c in cr.lista])
                                            + "\nCódigo (sha256 por ficheiro de `src/`):\n\n" + "\n".join(f"- `{k}` {v}" for k, v in acc["codigo"].items()) + "\n")


def ensaio():
    """O mesmo código de ponta a ponta com o dev. Nunca lê o teste real."""
    MODO_ENSAIO["ativo"] = True
    cr = Criterios()
    autoteste(cr)
    print("\nENSAIO (dev: treino nas dobras 1-4, pseudo-teste = dobra 0):", flush=True)
    ctx = ctx_ensaio()
    assert ctx.pasta.resolve() == (PASTA_REAL / "ensaio").resolve()
    antes = listar(PASTA_REAL, "ensaio") + [str(LOCK_REAL)] * LOCK_REAL.exists()
    if ctx.pasta.exists():
        shutil.rmtree(ctx.pasta)  # só a pasta do ensaio, nunca a real
    ctx.pasta.mkdir(parents=True)
    treino, alvo, va = dados_ensaio()
    cr.ok("E0 o treino do ensaio não contém nenhum URL nem grupo do pseudo-teste", len(set(treino["url"]) & set(alvo["url"])) == 0 and len(set(treino["grupo"]) & set(alvo["grupo"])) == 0)
    t0 = time.time()
    congelar(ctx, treino, carregar_embeddings(treino["url"]))
    man = json.loads(ctx.manifesto.read_text())
    cr.ok("E1 os 5 modelos treinados convergem (n_iter < max_iter) e o manifesto foi gravado", all(m["n_iter"] < m["max_iter"] for m in man["modelos"].values() if m["n_iter"]) and ctx.manifesto.exists(), f"{time.time() - t0:.0f}s")
    cr.ok("E2 `verificar` (hashes do código, modelos, embeddings e treino) não dá erros", verificar_manifesto(ctx, treino) == [])
    emb_fn = lambda d: carregar_embeddings(d["url"])
    avaliar(ctx, lambda: treino, lambda: alvo, emb_fn, preflight_corpus)
    P = pd.read_csv(ctx.predicoes, keep_default_na=False)
    y_true = P["y_true"].to_numpy()
    cr.ok("E3a o pseudo-teste previsto tem a mesma ordem e os mesmos rótulos que a dobra 0", np.array_equal(y_true, alvo["tipo"].to_numpy()) and list(P["url"]) == list(alvo["url"]))
    ref = referencia_dobra0(va, y_true)
    yi = np.array([CLASSES.index(v) for v in y_true])
    difs, iguais = {}, {}
    for i in IDS:
        f = float(stats_de_cm(cm_vetor(yi, np.array([CLASSES.index(v) for v in P[i]]))[None, :])["f1m"][0])
        difs[i], iguais[i] = round(f - ref[i][0], 5), round(float((P[i].to_numpy() == ref[i][1]).mean()), 4)
    cr.ok("E3 o F1-macro da dobra 0 dos 7 modelos reproduz o da CV guardada (|dif| <= 0,001, a tolerância da D046)", all(abs(d) <= 0.001 for d in difs.values()), f"dif {difs}; fração de previsões iguais {iguais}")
    h = sha256_ficheiro(ctx.predicoes)
    cr.recusa("E4 a segunda execução de `avaliar` é recusada", lambda: avaliar(ctx, lambda: treino, lambda: alvo, emb_fn, preflight_corpus))
    cr.ok("E4b predicoes.csv fica inalterado depois da recusa", sha256_ficheiro(ctx.predicoes) == h)
    lock = json.loads(ctx.lock.read_text())
    cr.ok("E5 o lock ficou 'concluido' com o sha256 das previsões", lock["estado"] == "concluido" and lock["predicoes_sha256"] == h, {k: lock[k] for k in ("estado", "n_alvo")})
    with tempfile.TemporaryDirectory() as td:
        c2 = Contexto("ensaio", Path(td))
        criar_lock(c2, {})  # simula um programa que falhou depois de criar o lock e antes de gravar as previsões
        cr.recusa("E6 com o lock 'aberto' e sem previsões, `avaliar` recusa e não faz nada", lambda: avaliar(c2, lambda: treino, lambda: (_ for _ in ()).throw(AssertionError("leu o alvo")), emb_fn))
    with tempfile.TemporaryDirectory() as td:
        c3 = Contexto("ensaio", Path(td) / "x")
        shutil.copytree(ctx.pasta, c3.pasta, ignore=shutil.ignore_patterns("teste_aberto.lock", "predicoes.csv", "metricas*", "resultado.md"))
        m3 = json.loads(c3.manifesto.read_text()); m3["codigo"]["src/teste_a.py"] = "0" * 64
        c3.manifesto.write_text(json.dumps(m3))
        e1 = verificar_manifesto(c3, treino)
        c3.manifesto.write_text(json.dumps(man))
        b = bytearray((c3.pasta / "modelos" / "M2.joblib").read_bytes()); b[100] ^= 1
        (c3.pasta / "modelos" / "M2.joblib").write_bytes(bytes(b))
        e2 = verificar_manifesto(c3, treino)
        cr.ok("E7 o manifesto deteta um hash de código alterado e um modelo adulterado", any("código" in e for e in e1) and any("modelo M2" in e for e in e2), {"codigo": e1[:1], "modelo": e2[:1]})
        cr.recusa("E8 `avaliar` com manifesto adulterado recusa ANTES de criar o lock (e sem ler o alvo)", lambda: avaliar(c3, lambda: treino, lambda: (_ for _ in ()).throw(AssertionError("leu o alvo")), emb_fn))
        cr.ok("E8b nenhum lock foi criado na pasta adulterada", not c3.lock.exists())
    cont = pd.read_csv(ctx.pasta / "contagens_classe.csv").set_index("classe")["n"]
    cr.ok("E9 as contagens por classe impressas no passo 'abrir' somam o pseudo-teste e coincidem com o cálculo independente", int(cont.sum()) == len(alvo) and all(int(cont[c]) == int((alvo["tipo"] == c).sum()) for c in CLASSES), dict(cont))
    # medir só precisa de predicoes.csv: corre numa pasta que só o tem, e é determinístico
    with tempfile.TemporaryDirectory() as td:
        c4 = Contexto("ensaio", Path(td))
        shutil.copy(ctx.predicoes, c4.predicoes)
        medir(c4)
        iguais_ = all(sha256_ficheiro(ctx.pasta / f) == sha256_ficheiro(c4.pasta / f) for f in ("metricas.csv", "metricas_por_classe.csv", "comparacoes.csv", "matrizes_confusao.csv"))
    cr.ok("E10 `medir` funciona só com predicoes.csv (sem manifesto, modelos nem lock) e dá exatamente os mesmos ficheiros", iguais_)
    G = pd.read_csv(ctx.pasta / "metricas.csv"); PC = pd.read_csv(ctx.pasta / "metricas_por_classe.csv")
    dentro = all(r.f1_macro_ic_lo - 1e-9 <= r.f1_macro <= r.f1_macro_ic_hi + 1e-9 and r.exatidao_ic_lo - 1e-9 <= r.exatidao <= r.exatidao_ic_hi + 1e-9 for r in G.itertuples())
    cr.ok("E11 a estimativa pontual de F1-macro e de exatidão cai dentro do IC de cada modelo; há F1 por classe com IC (7 modelos x 5 classes)", dentro and len(PC) == 35 and PC["f1_ic_lo"].notna().all())
    C = pd.read_csv(ctx.pasta / "comparacoes.csv")
    cr.ok("E12 há 5 comparações (K1, K2, K2b, K3, K4) com p de Holm >= p bruto e <= 1", len(C) == 5 and (C["p_holm"] + 1e-12 >= C["p_bruto"]).all() and (C["p_holm"] <= 1).all(), list(C["comparacao"]))
    cr.ok("E13 existem expectativas.csv (7 linhas), subconjunto_dificil.csv e resultado.md", len(pd.read_csv(ctx.pasta / "expectativas.csv")) == 7 and (ctx.pasta / "subconjunto_dificil.csv").exists() and (ctx.pasta / "resultado.md").exists())
    cr.ok("E15 o pré-voo sobre os ficheiros reais (todas as notícias para classificação têm embeddings e texto) não dá erros", preflight_corpus() == [])
    with tempfile.TemporaryDirectory() as td:
        c5 = Contexto("ensaio", Path(td) / "y")
        shutil.copytree(ctx.pasta, c5.pasta, ignore=shutil.ignore_patterns("teste_aberto.lock", "predicoes.csv", "metricas*", "resultado.md"))
        def falha():
            raise RuntimeError("falha simulada depois do lock")
        try:
            avaliar(c5, lambda: treino, falha, emb_fn, preflight_corpus)
            propagou = False
        except RuntimeError:
            propagou = True
        l5 = json.loads(c5.lock.read_text())
        cr.ok("E16 uma falha depois do lock propaga-se e fica registada no lock ('falhou_apos_abrir' + erro)", propagou and l5["estado"] == "falhou_apos_abrir" and "falha simulada" in l5["erro"], l5["estado"])
        cr.recusa("E16b depois dessa falha, repetir `avaliar` é recusado", lambda: avaliar(c5, lambda: treino, lambda: alvo, emb_fn, preflight_corpus))
    depois = listar(PASTA_REAL, "ensaio") + [str(LOCK_REAL)] * LOCK_REAL.exists()
    cr.ok("E14 o ensaio não escreveu nada na pasta real nem criou o lock real (só em data/teste_a/ensaio/)", antes == depois)
    escrever_aceitacao(ctx, cr)
    print(f"\n{'TUDO PASSOU' if cr.passou else 'HÁ FALHAS'}: {sum(c['passou'] for c in cr.lista)} de {len(cr.lista)} critérios (ver {ctx.pasta / 'aceitacao.md'})", flush=True)
    return 0 if cr.passou else 1


# ------------------------------------------------------------------ comandos reais

def congelar_real(pasta_ensaio=None):
    guarda_d047()
    pe = Path(pasta_ensaio or PASTA_REAL / "ensaio") / "aceitacao.json"
    if not pe.exists():
        raise SystemExit(f"RECUSADO: falta {pe}; corre primeiro `ensaio`.")
    acc = json.loads(pe.read_text())
    if not acc["passou"]:
        raise SystemExit("RECUSADO: o ensaio não passou.")
    erros = comparar_codigo(acc["codigo"], hash_codigo())
    if erros:
        raise SystemExit("RECUSADO: o código mudou depois do ensaio que passou:\n  " + "\n  ".join(erros))
    ctx = ctx_real()
    if ctx.manifesto.exists():
        raise SystemExit(f"RECUSADO: {ctx.manifesto} já existe (já congelado).")
    recusar_se_lock(ctx)
    df = dados_dev_real()
    return congelar(ctx, df, carregar_embeddings(df["url"]))


def avaliar_real(abrir, frase):
    if not abrir or frase != FRASE:
        raise SystemExit(f'RECUSADO: o teste só se abre com --abrir-teste --frase "{FRASE}" (a frase exata que o Gonçalo escreve).')
    if MODO_ENSAIO["ativo"]:
        raise SystemExit("RECUSADO: modo de ensaio ativo.")
    guarda_d047()
    return avaliar(ctx_real(), dados_dev_real, _abrir_teste_real, lambda d: carregar_embeddings(d["url"]), preflight_corpus)


def verificar(modo_ensaio):
    ctx, treino = (ctx_ensaio(), dados_ensaio()[0]) if modo_ensaio else (ctx_real(), dados_dev_real())
    erros = verificar_manifesto(ctx, treino)
    print("manifesto OK: hashes do código, modelos, embeddings e treino coincidem" if not erros else "FALHOU:\n  " + "\n  ".join(erros))
    return 1 if erros else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("autoteste")
    sub.add_parser("ensaio")
    sub.add_parser("congelar")
    v = sub.add_parser("verificar"); v.add_argument("--ensaio", action="store_true")
    m = sub.add_parser("medir"); m.add_argument("--ensaio", action="store_true")
    a = sub.add_parser("avaliar"); a.add_argument("--abrir-teste", action="store_true"); a.add_argument("--frase", default="")
    args = ap.parse_args()
    if args.cmd == "autoteste":
        MODO_ENSAIO["ativo"] = True
        cr = Criterios()
        autoteste(cr)
        print(f"\n{'TUDO PASSOU' if cr.passou else 'HÁ FALHAS'}: {sum(c['passou'] for c in cr.lista)} de {len(cr.lista)}")
        sys.exit(0 if cr.passou else 1)
    if args.cmd == "ensaio":
        sys.exit(ensaio())
    if args.cmd == "congelar":
        congelar_real()
    elif args.cmd == "avaliar":
        avaliar_real(args.abrir_teste, args.frase)
    elif args.cmd == "verificar":
        sys.exit(verificar(args.ensaio))
    elif args.cmd == "medir":
        medir(ctx_ensaio() if args.ensaio else ctx_real())


if __name__ == "__main__":
    main()
