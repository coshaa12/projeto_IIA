"""Embeddings de frases (T5): uma representação alternativa ao TF-IDF.

Modelo: paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers), em CPU (D033). O corpo do texto
(sem o título, D018) é cortado em blocos de ~BLOCO palavras (o modelo vê no máximo 128 tokens de cada vez),
até MAX_BLOCOS blocos, e a embedding da notícia é a média das dos blocos, normalizada.

Duas variantes: "normal" e "mascara" (as expressões que definem o rótulo, de src/filtro.py, substituídas
por um marcador neutro; a ablação da D018). Em texto com acentos: a máscara procura no texto sem acentos e
aplica-se nas mesmas posições do original (se o texto sem acentos tiver outro comprimento, usa-se este).

Cobre as 21 143 notícias do corpus final (sem cópias da mesma fonte). Saída em data/embeddings/:
    <variante>.npy   matriz (n, 384) float32, pela ordem de urls.csv
    urls.csv         url de cada linha

Uso:
    python -m src.embeddings --variante normal|mascara [--limite N]
"""

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.filtro import TIPOS
from src.pesquisa import sem_acentos

MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
BLOCO = 90        # palavras por bloco (~128 tokens em português)
MAX_BLOCOS = 3    # primeiras ~270 palavras (a mediana das notícias tem 416)
MARCADOR = "eleição"  # palavra neutra em português (o modelo não conhece marcadores artificiais)


def mascarar(texto):
    """Substitui as expressões que definem o tipo de eleição por um marcador neutro."""
    s = sem_acentos(texto)
    spans = []
    for p in TIPOS.values():
        for m in p.finditer(s):
            fim = m.end()
            while fim < len(s) and s[fim].isalpha():  # "autarquica" apanha também "autarquicas"
                fim += 1
            spans.append((m.start(), fim))
    spans.sort()
    if not spans:
        return texto
    base = texto if len(s) == len(texto) else s
    out, pos = [], 0
    for a, b in spans:
        if a < pos:
            continue
        out.append(base[pos:a])
        out.append(MARCADOR)
        pos = b
    out.append(base[pos:])
    return "".join(out)


def blocos(texto):
    pal = texto.split()
    return [" ".join(pal[i:i + BLOCO]) for i in range(0, min(len(pal), BLOCO * MAX_BLOCOS), BLOCO)] or [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", choices=["normal", "mascara"], required=True)
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--pasta", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--limite", type=int)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limpo", type=Path, help="jsonl (url, texto) sem lixo de página: recalcula só as notícias cujos blocos mudam "
                                                "e copia o resto de <variante>.npy; grava <variante>_limpo.npy")
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(args.threads)

    s = pd.read_csv(args.split, keep_default_na=False, usecols=["url", "duplicado"], low_memory=False)
    urls = s[s["duplicado"].astype(str) != "True"]["url"]
    t = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    df = pd.DataFrame({"url": urls}).merge(t, on="url", how="left")
    df["texto"] = df["texto"].fillna("")
    if args.limite:
        df = df.head(args.limite)
    print(f"{len(df)} notícias, variante {args.variante}", flush=True)

    textos = df["texto"].map(mascarar) if args.variante == "mascara" else df["texto"]
    mudou, base = None, None
    if args.limpo:
        guardadas = pd.read_csv(args.pasta / "urls.csv")["url"]
        assert guardadas.tolist() == df["url"].tolist(), "urls.csv não corresponde à ordem atual"
        base = np.load(args.pasta / f"{args.variante}.npy")
        limpo = pd.read_json(args.limpo, lines=True).drop_duplicates("url").set_index("url")["texto"]
        novo = df["url"].map(limpo).fillna(df["texto"])
        novo = novo.map(mascarar) if args.variante == "mascara" else novo
        mudou = [i for i, (a, b) in enumerate(zip(textos, novo)) if blocos(a) != blocos(b)]
        print(f"{len(mudou)} notícias com blocos diferentes (de {len(df)}); as outras reutilizam a embedding existente", flush=True)
        textos = novo.iloc[mudou]
    todos, dono = [], []
    for i, x in enumerate(textos):
        b = blocos(x)
        todos += b
        dono += [i] * len(b)
    print(f"{len(todos)} blocos", flush=True)

    modelo = SentenceTransformer(MODELO, device="cpu")
    modelo.max_seq_length = 128
    # ordenar por comprimento acelera (menos padding); a ordem original recupera-se no fim
    ordem = np.argsort([len(x) for x in todos])
    emb = np.zeros((len(todos), modelo.get_sentence_embedding_dimension()), dtype=np.float32)
    t0 = time.time()
    lote = 2048
    for i in range(0, len(ordem), lote):
        idx = ordem[i:i + lote]
        emb[idx] = modelo.encode([todos[j] for j in idx], batch_size=64, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=False)
        feito = i + len(idx)
        print(f"{feito}/{len(todos)} blocos ({time.time() - t0:.0f} s)", flush=True)

    dono = np.array(dono)
    doc = np.zeros((len(textos), emb.shape[1]), dtype=np.float32)
    np.add.at(doc, dono, emb)
    doc /= np.maximum(np.linalg.norm(doc, axis=1, keepdims=True), 1e-9)
    args.pasta.mkdir(parents=True, exist_ok=True)
    if args.limpo:
        completo = base.copy()
        completo[mudou] = doc
        np.save(args.pasta / f"{args.variante}_limpo.npy", completo)
        print(f"gravado {args.pasta / (args.variante + '_limpo.npy')} {completo.shape}; {len(mudou)} recalculadas em {time.time() - t0:.0f} s")
        return
    nome = args.variante + (f"_limite{args.limite}" if args.limite else "")
    np.save(args.pasta / f"{nome}.npy", doc)
    df[["url"]].to_csv(args.pasta / ("urls.csv" if not args.limite else f"urls_limite{args.limite}.csv"), index=False)
    print(f"gravado {args.pasta / (nome + '.npy')} {doc.shape} em {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
