"""Pré-processamento para português (T4): passos, estudo do efeito de cada um e função reutilizável.

`preparar(texto, cfg)` transforma um texto numa lista de tokens segundo uma configuração
(minúsculas, números, acentos, stopwords, radical/lema, máscara do tipo de eleição). O estudo mede,
para cada configuração, o tamanho do vocabulário e o F1-macro de TF-IDF + regressão logística em
validação cruzada **só no dev do esquema A** (o teste não é aberto), com os folds por grupo de
quase-duplicados (D022) para uma cópia não ficar em treino e em validação ao mesmo tempo.
Só usa o corpo do texto, sem o título (D018).

Saídas em data/preprocessamento/: estudo.csv, estudo.md, exemplos.md e, com --lemas, lemas.pkl.

Uso:
    python -m src.preprocessar --lemas     # uma vez (lematização com o spaCy, demora)
    python -m src.preprocessar             # estudo
"""

import argparse
import pickle
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline

from src.filtro import TIPOS
from src.pesquisa import sem_acentos

SEMENTE = 42
TOKEN = re.compile(r"\w+")
NUMERO = re.compile(r"\d+")
MASCARA = "tipoeleicao"  # marcador neutro (D018)
EXEMPLO = ("O PS venceu as eleições legislativas de 2019 com 36,3% dos votos; António Costa foi reconduzido "
           "como primeiro-ministro e os autarcas das câmaras municipais criticaram o Governo.")

# configurações do estudo (cada uma muda um passo em relação à anterior, ver `ESTUDO`)
BASE = dict(minusculas=False, numeros="manter", acentos="manter", stop=False, radical=None, mascara=False)


@lru_cache(maxsize=1)
def _stopwords():
    from nltk.corpus import stopwords
    return frozenset(stopwords.words("portuguese"))


@lru_cache(maxsize=None)
def _radical(nome):
    from nltk.stem import RSLPStemmer, SnowballStemmer
    s = RSLPStemmer() if nome == "rslp" else SnowballStemmer("portuguese")
    return lru_cache(maxsize=None)(s.stem)


@lru_cache(maxsize=None)
def tirar_acentos(t):
    # só os diacríticos; mantém maiúsculas (sem_acentos também faz minúsculas); em cache (o vocabulário é pequeno)
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


# Máscara do tipo de eleição (D018, corrigida na D040). Duas camadas, em texto sem acentos e em minúsculas:
#  1. as expressões que definem o rótulo (src/filtro.py), estendidas até ao fim da palavra. Sem a extensão, o padrão
#     "autarquica" deixava o "s" de "autarquicas" como token a seguir ao marcador, e esse "s" identificava a classe
#     (85% das autárquicas do dev contra 2-3% das outras classes);
#  2. as formas soltas que a D018 enumera: legislativa(s), autárquica(s), presidencial/presidenciais, europeia(s),
#     regional/regionais. A versão anterior só mascarava as expressões do filtro e deixava, por exemplo, "regional".
# Não se mascaram os termos de contexto (autarca, autárquico, câmara, Belém, presidência, europeu...): D018.
VERSAO_MASCARA = "D040"
_MASCARA_FILTRO = [re.compile("(?:" + p.pattern + r")\w*") for p in TIPOS.values()]
_MASCARA_SOLTAS = re.compile(r"\b(?:legislativas?|autarquicas?|presidencia(?:l|is)|europeias?|regiona(?:l|is))\b")


def mascarar_tipo(texto):
    """Texto sem acentos e em minúsculas, com as menções ao tipo de eleição substituídas pelo marcador neutro."""
    texto = sem_acentos(texto)
    for padrao in _MASCARA_FILTRO:
        texto = padrao.sub(f" {MASCARA} ", texto)
    return _MASCARA_SOLTAS.sub(f" {MASCARA} ", texto)


def preparar(texto, cfg, lemas=None):
    """Lista de tokens de `texto` segundo `cfg` (chaves de BASE). `lemas`: lemas já calculados (radical='lema')."""
    if cfg["mascara"]:
        texto = mascarar_tipo(texto)
    toks = lemas if lemas is not None else TOKEN.findall(texto)
    if cfg["minusculas"] or cfg["mascara"]:
        toks = [t.lower() for t in toks]
    if cfg["acentos"] == "tirar":
        toks = [tirar_acentos(t) for t in toks]
    if cfg["numeros"] != "manter":
        toks = ["NUM" if NUMERO.fullmatch(t) else t for t in toks] if cfg["numeros"] == "NUM" else \
               [t for t in toks if not NUMERO.fullmatch(t)]
    if cfg["stop"]:
        sw = _stopwords() if cfg["acentos"] == "manter" else frozenset(tirar_acentos(w) for w in _stopwords())
        toks = [t for t in toks if t.lower() not in sw]
    if cfg["radical"] in ("rslp", "snowball"):
        st = _radical(cfg["radical"])
        toks = [st(t) for t in toks]
    return toks


# Estudo: (nome, mudanças em relação à configuração indicada por `de`)
ESTUDO = [
    ("E0 bruto: \\w+, maiúsculas e acentos como vêm", None, {}),
    ("E1 + minúsculas", "E0", dict(minusculas=True)),
    ("E2 + números -> NUM", "E1", dict(numeros="NUM")),
    ("E2b números removidos (em vez de NUM)", "E1", dict(numeros="remover")),
    ("E3 + sem acentos", "E2", dict(acentos="tirar")),
    ("E4 + stopwords (NLTK, 207)", "E2", dict(stop=True)),
    ("E5 E4 + radical RSLP", "E4", dict(radical="rslp")),
    ("E6 E4 + radical Snowball", "E4", dict(radical="snowball")),
    ("E7 E4 + lematização (spaCy)", "E4", dict(radical="lema")),
    ("E8 E4 + sem acentos + máscara do tipo de eleição", "E4", dict(acentos="tirar", mascara=True)),
]


def configuracoes():
    cfgs = {}
    for nome, de, mud in ESTUDO:
        chave = nome.split()[0]
        cfgs[chave] = (nome, {**(cfgs[de][1] if de else BASE), **mud})
    return cfgs


def carregar_dev(recolha, split):
    s = pd.read_csv(split, keep_default_na=False, low_memory=False,
                    usecols=["url", "tipo", "grupo", "para_classificacao", "a"])
    s = s[(s["para_classificacao"].astype(str) == "True") & (s["a"] == "dev")].reset_index(drop=True)
    t = pd.read_json(recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    return s.merge(t, on="url", how="left").dropna(subset=["texto"]).reset_index(drop=True)


def gerar_lemas(df, saida):
    """Lemas do spaCy (pt_core_news_sm), sem analisador sintático nem NER; só tokens com letras/dígitos."""
    import spacy
    nlp = spacy.load("pt_core_news_sm", disable=["parser", "ner"])
    nlp.max_length = 2_000_000
    t0 = time.time()
    lemas = []
    for i, doc in enumerate(nlp.pipe(df["texto"].tolist(), batch_size=32, n_process=4)):
        lemas.append([t.lemma_ for t in doc if TOKEN.fullmatch(t.lemma_)])
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(df)} ({time.time() - t0:.0f} s)", flush=True)
    saida.parent.mkdir(parents=True, exist_ok=True)
    with open(saida, "wb") as f:
        pickle.dump({"url": df["url"].tolist(), "lemas": lemas}, f)
    print(f"lemas gravados em {saida} ({time.time() - t0:.0f} s)")


def f1_cv(docs, y, grupos):
    pipe = make_pipeline(
        TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=3, sublinear_tf=True),
        LogisticRegression(C=10, max_iter=300))
    r = cross_validate(pipe, docs, y, groups=grupos, cv=GroupKFold(n_splits=5), scoring="f1_macro", n_jobs=5)
    return r["test_score"].mean(), r["test_score"].std()


def estudo(df, lemas, pasta):
    pasta.mkdir(parents=True, exist_ok=True)
    cfgs = configuracoes()
    linhas = []
    for chave, (nome, cfg) in cfgs.items():
        if cfg["radical"] == "lema" and lemas is None:
            print(f"{chave}: sem lemas.pkl (correr com --lemas); saltado")
            continue
        t0 = time.time()
        if cfg["radical"] == "lema":
            docs_t = [preparar("", cfg, lemas=l) for l in lemas]
        else:
            docs_t = [preparar(x, cfg) for x in df["texto"]]
        n_tok = sum(len(d) for d in docs_t)
        cont = pd.Series([t for d in docs_t for t in d]).value_counts()
        docs = [" ".join(d) for d in docs_t]
        f1, dp = f1_cv(docs, df["tipo"], df["grupo"])
        linhas.append({"config": nome, "tokens": n_tok, "vocabulario": len(cont), "hapax": int((cont == 1).sum()),
                       "vocab_df>=3": int((pd.Series([t for d in docs_t for t in set(d)]).value_counts() >= 3).sum()),
                       "f1_macro": round(f1, 4), "dp_folds": round(dp, 4), "segundos": round(time.time() - t0)})
        print(f"{nome:58} tokens {n_tok:>10,} vocab {len(cont):>8,}  F1 {f1:.4f} ± {dp:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    t = pd.DataFrame(linhas)
    t.to_csv(pasta / "estudo.csv", index=False)
    escrever_tabelas(t, pasta)
    return t


def tabela_md(t):
    cab = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v) for v in r) + " |"
                          for r in t.itertuples(index=False))


def escrever_tabelas(t, pasta):
    """estudo.md (tabela) e exemplos.md (a mesma frase em cada configuração)."""
    (pasta / "estudo.md").write_text(tabela_md(t) + "\n")
    ex = []
    for chave, (nome, cfg) in configuracoes().items():
        if cfg["radical"] == "lema":
            continue
        ex.append(f"**{nome}**\n\n`{' '.join(preparar(EXEMPLO, cfg))}`\n")
    (pasta / "exemplos.md").write_text(f"Frase: {EXEMPLO}\n\n" + "\n".join(ex))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--pasta", type=Path, default=Path("data/preprocessamento"))
    ap.add_argument("--lemas", action="store_true", help="gerar os lemas com o spaCy (demora) e sair")
    args = ap.parse_args()

    df = carregar_dev(args.recolha, args.split)
    print(f"dev do esquema A: {len(df)} notícias, {df['grupo'].nunique()} grupos; classes {df['tipo'].value_counts().to_dict()}")
    ficheiro = args.pasta / "lemas.pkl"
    if args.lemas:
        gerar_lemas(df, ficheiro)
        return
    lemas = None
    if ficheiro.exists():
        d = pickle.load(open(ficheiro, "rb"))
        assert d["url"] == df["url"].tolist(), "lemas.pkl não corresponde ao dev atual: gerar de novo"
        lemas = d["lemas"]
    estudo(df, lemas, args.pasta)


if __name__ == "__main__":
    main()
