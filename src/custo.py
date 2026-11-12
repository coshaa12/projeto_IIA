"""T10: custo computacional medido de forma reprodutível (tempo, memória, tamanho dos modelos).

Cada etapa corre num processo à parte (o pico de memória é só dela) e repete-se N vezes (mediana e intervalo).
Só usa o dev (o teste não é aberto). Tudo em CPU (sem GPU, D033).

Etapas:
  treino      pré-processamento E4, TF-IDF 1-2 gramas, SVM linear (C=3): tempos, tamanho do modelo, memória;
              e inferência do mesmo pipeline: latência por notícia (uma de cada vez) e débito por 1000
  embeddings  carregar o modelo de frases, codificar notícias (blocos de 90 palavras, até 3), 12 fios e 1 fio
  agrupamento k-médias (k=8, embeddings) e NMF (k=8, TF-IDF) sobre as matrizes em cache
  extracao    spaCy (carregar e NER por notícia) e as regras de partidos
  picos       deteção de picos de cobertura

Uso:
    python -m src.custo [--repeticoes 3] [--etapas treino embeddings ...]
Saídas em data/custo/: custo.csv (uma linha por etapa e métrica), custo.md, hardware.json.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEMENTE = 42
ETAPAS = ["treino", "embeddings", "agrupamento", "extracao", "picos"]


def rss_mb():
    with open("/proc/self/status") as f:
        for linha in f:
            if linha.startswith("VmRSS"):
                return int(linha.split()[1]) / 1024
    return float("nan")


def reset_pico():
    """Repõe o pico de memória (VmHWM) ao valor atual; devolve a memória atual. Assim o pico exclui o carregamento dos dados."""
    import gc
    gc.collect()
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass
    return rss_mb()


def pico_mb():
    try:
        with open("/proc/self/status") as f:
            for linha in f:
                if linha.startswith("VmHWM"):
                    return int(linha.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def acrescimo(out, base):
    """Memória que a etapa acrescenta aos dados já carregados: pico menos a memória logo após carregar."""
    out["rss_dados_mb"] = base
    out["pico_mb"] = pico_mb()
    out["acrescimo_pico_mb"] = out["pico_mb"] - base
    return out


def cronometrar(f, *a):
    t0 = time.perf_counter()
    c0 = time.process_time()
    r = f(*a)
    return r, time.perf_counter() - t0, time.process_time() - c0


# ----------------------------------------------------------------------------------------------------------------
def etapa_treino():
    import pickle

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    from src.preprocessar import carregar_dev, configuracoes, preparar

    df = carregar_dev(Path("data/recolha"), Path("data/split/split.csv"))
    cfg = configuracoes()["E4"][1]
    base = reset_pico()
    out = {"n_docs_treino": len(df)}
    docs, t, c = cronometrar(lambda: [" ".join(preparar(x, cfg)) for x in df["texto"]])
    out["preprocessar_s"] = t
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, min_df=3, sublinear_tf=True,
                          ngram_range=(1, 2), max_features=300000)
    X, t, c = cronometrar(vec.fit_transform, docs)
    out["tfidf_ajustar_s"] = t
    out["vocabulario"] = X.shape[1]
    svm = LinearSVC(C=3.0)
    _, t, c = cronometrar(svm.fit, X, df["tipo"].to_numpy())
    out["svm_treino_s"] = t
    out["treino_total_s"] = out["preprocessar_s"] + out["tfidf_ajustar_s"] + out["svm_treino_s"]
    out["modelo_mb"] = len(pickle.dumps((vec, svm))) / 1e6

    # inferência (mesmo pipeline): uma notícia de cada vez e em lote de 1000
    rng = np.random.default_rng(SEMENTE)
    amostra = [df["texto"].iloc[i] for i in rng.choice(len(df), 1000, replace=False)]
    lat = []
    for x in amostra[:300]:
        t0 = time.perf_counter()
        svm.predict(vec.transform([" ".join(preparar(x, cfg))]))
        lat.append((time.perf_counter() - t0) * 1000)
    out["inf_latencia_p50_ms"] = float(np.percentile(lat, 50))
    out["inf_latencia_p95_ms"] = float(np.percentile(lat, 95))
    _, t, c = cronometrar(lambda: svm.predict(vec.transform([" ".join(preparar(x, cfg)) for x in amostra])))
    out["inf_lote_s_por_1000"] = t
    return acrescimo(out, base)


def etapa_embeddings():
    import torch
    from sentence_transformers import SentenceTransformer

    from src.embeddings import MODELO, blocos
    from src.preprocessar import carregar_dev

    df = carregar_dev(Path("data/recolha"), Path("data/split/split.csv"))
    rng = np.random.default_rng(SEMENTE)
    textos = [df["texto"].iloc[i] for i in rng.choice(len(df), 120, replace=False)]
    base = reset_pico()
    out = {}
    torch.set_num_threads(12)
    modelo, t, _ = cronometrar(lambda: SentenceTransformer(MODELO, device="cpu"))
    out["carregar_modelo_s"] = t
    modelo.max_seq_length = 128
    out["parametros_milhoes"] = sum(p.numel() for p in modelo.parameters()) / 1e6
    out["dimensao"] = modelo.get_sentence_embedding_dimension()
    out["modelo_em_memoria_mb"] = rss_mb() - base
    bl = [blocos(x) for x in textos]
    out["blocos_por_noticia"] = float(np.mean([len(b) for b in bl]))
    plano = [x for b in bl for x in b]
    modelo.encode(plano[:16], batch_size=16)  # aquecimento (não conta)
    _, t, _ = cronometrar(lambda: modelo.encode(plano, batch_size=64, convert_to_numpy=True))
    out["codificar_12fios_s_por_1000_noticias"] = t / len(textos) * 1000
    lat = []
    for b in bl[:30]:
        t0 = time.perf_counter()
        modelo.encode(b, batch_size=64, convert_to_numpy=True)
        lat.append((time.perf_counter() - t0) * 1000)
    out["latencia_p50_ms_12fios"] = float(np.percentile(lat, 50))
    torch.set_num_threads(1)
    _, t, _ = cronometrar(lambda: modelo.encode([x for b in bl[:30] for x in b], batch_size=64, convert_to_numpy=True))
    out["codificar_1fio_s_por_1000_noticias"] = t / 30 * 1000
    return acrescimo(out, base)


def etapa_agrupamento():
    import scipy.sparse as sp
    from sklearn.cluster import KMeans
    from sklearn.decomposition import NMF

    emb = np.load("data/embeddings/mascara_limpo.npy")
    X = sp.load_npz("data/agrupamento_limpo/tfidf_mascara.npz")
    # o T7 agrupou as notícias com tipo (as linhas do TF-IDF); as embeddings têm todas, por isso amostra-se do mesmo tamanho
    emb = emb[np.random.default_rng(SEMENTE).choice(emb.shape[0], X.shape[0], replace=False)]
    base = reset_pico()
    out = {"n_docs": X.shape[0], "dimensao_emb": emb.shape[1], "vocab_tfidf": X.shape[1]}
    _, t, c = cronometrar(lambda: KMeans(8, n_init=10, random_state=SEMENTE).fit(emb))
    out["kmeans_k8_s"] = t
    _, t, c = cronometrar(lambda: NMF(8, init="nndsvda", max_iter=300, tol=1e-3, random_state=SEMENTE).fit(X))
    out["nmf_k8_s"] = t
    return acrescimo(out, base)


def etapa_extracao():
    import pandas as pd
    import spacy

    from src.extrair import extrair, partidos_dicionario

    d = pd.read_csv("data/extracao/desenvolvimento.csv").merge(
        pd.read_json("data/recolha/noticias.jsonl", lines=True)[["url", "texto"]], on="url")
    textos = d["texto"].fillna("").tolist()
    base = reset_pico()
    out = {"n_docs": len(textos), "palavras_mediana": float(np.median([len(x.split()) for x in textos]))}
    nlp, t, _ = cronometrar(lambda: spacy.load("pt_core_news_sm", disable=["lemmatizer"]))
    out["spacy_carregar_s"] = t
    _, t, _ = cronometrar(lambda: [partidos_dicionario(x) for x in textos])
    out["regras_ms_por_noticia"] = t / len(textos) * 1000
    extrair(textos[0], nlp)  # aquecimento
    _, t, _ = cronometrar(lambda: [extrair(x, nlp) for x in textos])
    out["spacy_ms_por_noticia"] = t / len(textos) * 1000
    return acrescimo(out, base)


def etapa_picos():
    import pandas as pd

    from src.picos import avaliar, semanal
    from src.split import ELEICOES

    df = pd.read_csv("data/split/split.csv")
    df = df[(~df["duplicado"]) & df["para_classificacao"] & df["tipo"].notna()]
    datas = pd.to_datetime(df["data_pub"], errors="coerce").dropna()
    base = reset_pico()
    todas = sorted(d for v in ELEICOES.values() for d in v)

    def tudo():
        s = semanal(datas)
        return avaliar(s, todas, 3.5, np.random.default_rng(SEMENTE))

    _, t, _ = cronometrar(tudo)
    return acrescimo({"picos_5000_permutacoes_s": t}, base)


FUNCOES = {"treino": etapa_treino, "embeddings": etapa_embeddings, "agrupamento": etapa_agrupamento,
           "extracao": etapa_extracao, "picos": etapa_picos}


# ----------------------------------------------------------------------------------------------------------------
def hardware():
    import sklearn
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    mem = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1e6
    versoes = {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__}
    for m in ("torch", "sentence_transformers", "spacy"):
        try:
            versoes[m] = __import__(m).__version__
        except Exception:
            pass
    return {"cpu": cpu, "fios_logicos": os.cpu_count(), "ram_gb": round(mem, 1), "gpu": "não usada", "so": platform.platform(),
            **versoes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=ETAPAS)
    ap.add_argument("--etapas", nargs="+", choices=ETAPAS, default=ETAPAS)
    ap.add_argument("--repeticoes", type=int, default=3)
    ap.add_argument("--pasta", type=Path, default=Path("data/custo"))
    a = ap.parse_args()
    if a.etapa:  # processo filho: imprime um JSON
        print("RESULTADO " + json.dumps(FUNCOES[a.etapa]()))
        return
    a.pasta.mkdir(parents=True, exist_ok=True)
    (a.pasta / "hardware.json").write_text(json.dumps(hardware(), indent=2, ensure_ascii=False))
    import pandas as pd
    linhas = []
    for e in a.etapas:
        corridas = []
        for r in range(a.repeticoes):
            p = subprocess.run([sys.executable, "-m", "src.custo", "--etapa", e], capture_output=True, text=True)
            ok = [l for l in p.stdout.splitlines() if l.startswith("RESULTADO ")]
            if not ok:
                raise SystemExit(f"etapa {e} falhou:\n{p.stderr[-1500:]}")
            corridas.append(json.loads(ok[-1][10:]))
            print(f"{e} repetição {r + 1}/{a.repeticoes} feita", flush=True)
        for k in corridas[0]:
            v = np.array([c[k] for c in corridas], dtype=float)
            linhas.append({"etapa": e, "metrica": k, "mediana": float(np.median(v)), "minimo": float(v.min()), "maximo": float(v.max())})
    t = pd.DataFrame(linhas)
    t.to_csv(a.pasta / "custo.csv", index=False)
    md = ["| etapa | métrica | mediana | min | max |", "|---|---|---|---|---|"]
    md += [f"| {r.etapa} | {r.metrica} | {r.mediana:.4g} | {r.minimo:.4g} | {r.maximo:.4g} |" for r in t.itertuples()]
    (a.pasta / "custo.md").write_text("\n".join(md) + "\n")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
