"""Demonstração do pipeline sobre UM documento novo (apresentação, enunciado: documento indicado pelo docente).

Passos, todos com código do projeto e modelos CONGELADOS (nada é treinado aqui, o teste não é lido):
  1. Âmbito      pré-filtro e filtro de eleições (src/filtro.py): é uma notícia sobre eleições portuguesas?
  2. Tipo        duas respostas: regra de palavras-chave (M1) e SVM TF-IDF 1-2-gramas (M2, congelado em data/teste_a/modelos)
  3. Entidades   partidos e candidatos (extrator v1, congelado: src/extrair.py)
  4. Alertas     quando o documento sai do âmbito ou as duas respostas discordam (o que a análise de falhas do T9 mostrou)

Entrada (uma só):
    --texto "…" [--titulo "…"]     texto colado
    --ficheiro caminho             .txt, ou .html (extraído com trafilatura, como na recolha)
    --url https://…                descarrega a página e extrai (precisa de rede)
    --falha N                      caso N (1 a 51) da análise de falhas T9: lê o texto da recolha (são notícias do desenvolvimento)

Opcional (mais lento, ~10-20 s a carregar o modelo de embeddings):
    --similares [K]                as K notícias do desenvolvimento mais parecidas (pesquisa semântica, MiniLM; K=5 por omissão)

Uso:  python -m src.demo --ficheiro noticia.txt
"""

import warnings

warnings.filterwarnings("ignore")  # avisos de torch/nltk sujam a saída da demonstração

import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.classificar import CLASSES, regra_palavras, texto_pre
from src.filtro import classificar as filtro_classificar
from src.filtro import contar

MODELO = Path("data/teste_a/modelos/M2.joblib")
MANIFESTO = Path("data/teste_a/manifesto.json")
EMB = Path("data/embeddings")
SPLIT = Path("data/split/split.csv")
CORPUS = Path("data/recolha/corpus.csv")
RECOLHA = Path("data/recolha/noticias.jsonl")
AMOSTRA_T9 = Path("data/analise_erros/amostra_lida.csv")
MOTIVOS = {
    "texto_curto": "texto com menos de 300 caracteres",
    "internacional": "secção internacional do jornal",
    "sem_tipo": "o texto não usa nenhuma expressão de tipo de eleição",
    "fora_ambito": "o título fala de eleições de outro tipo (internas, de associações, etc.)",
    "estrangeiro": "o título aponta para uma eleição noutro país",
}


def ler_entrada(a):
    """Devolve (titulo, texto, origem, info_extra)."""
    if a.texto:
        return a.titulo or "", a.texto, "texto colado", None
    if a.ficheiro:
        p = Path(a.ficheiro)
        conteudo = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix.lower() in (".html", ".htm"):
            return _de_html(conteudo, str(p))
        return a.titulo or p.stem, conteudo, str(p), None
    if a.url:
        import trafilatura
        html = trafilatura.fetch_url(a.url)
        if not html:
            raise SystemExit(f"Não consegui descarregar {a.url}. Use --ficheiro ou --texto.")
        return _de_html(html, a.url)
    if a.falha:
        t9 = pd.read_csv(AMOSTRA_T9)
        if not 1 <= a.falha <= len(t9):
            raise SystemExit(f"--falha vai de 1 a {len(t9)}")
        linha = t9.iloc[a.falha - 1]
        for ln in open(RECOLHA, encoding="utf-8"):
            if linha["url"] in ln:
                r = json.loads(ln)
                if r["url"] == linha["url"]:
                    extra = {"filtro": linha["real"], "oof": linha["previsto"]}
                    return r.get("titulo") or "", r["texto"], f"T9, caso {a.falha}: {linha['url']}", extra
        raise SystemExit("caso não encontrado na recolha")
    raise SystemExit("Indique uma entrada: --texto, --ficheiro, --url ou --falha N")


def _de_html(html, origem):
    from src.noticia import extrair
    r = extrair(html)
    if not r:
        raise SystemExit("Não foi possível extrair texto desta página.")
    return r["titulo"] or "", r["texto"], origem, None


def carregar_modelo():
    if not MODELO.exists():
        raise SystemExit(f"Falta {MODELO}: o modelo congelado não está no repositório (ver README).")
    return joblib.load(MODELO)


def tipo_pelo_modelo(modelo, texto):
    df = pd.DataFrame({"texto": [texto]})
    X = modelo["vec"].transform(texto_pre(df, "normal"))
    clf = modelo["clf"]
    s = clf.decision_function(X)[0]
    ordem = sorted(zip(clf.classes_, s), key=lambda x: -x[1])
    return ordem


def entidades(texto):
    import spacy
    from src.extrair import extrair
    nlp = spacy.load("pt_core_news_sm", disable=["lemmatizer"])
    x = extrair(texto, nlp)
    partidos = sorted(set(x["partidos_dic"]) | set(x["partidos_spacy"]))
    candidatos = sorted(set(x["cand_contexto"]) | set(x["cand_figuras"]))
    return partidos, candidatos


def similares(texto, k):
    """Pesquisa semântica: as k notícias do DESENVOLVIMENTO com embedding mais próxima (cosseno).
    Mesma embedding do projeto (src/embeddings.py, variante normal): MiniLM, blocos de 90 palavras, média normalizada.
    O conjunto de teste fica de fora (só se usa a coluna que diz se é desenvolvimento)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from src.embeddings import MODELO as NOME, blocos
    m = SentenceTransformer(NOME, device="cpu")
    m.max_seq_length = 128
    e = m.encode(blocos(texto), batch_size=16, show_progress_bar=False, convert_to_numpy=True).sum(axis=0)
    e = e / max(float(np.linalg.norm(e)), 1e-9)
    urls = pd.read_csv(EMB / "urls.csv")["url"]
    mat = np.load(EMB / "normal.npy")
    s = pd.read_csv(SPLIT, keep_default_na=False, usecols=["url", "a"], low_memory=False).drop_duplicates("url").set_index("url")["a"]
    dev = (urls.map(s) == "dev").to_numpy()
    sim = np.where(dev, mat @ e, -1.0)
    top = np.argsort(-sim)[:k]
    c = pd.read_csv(CORPUS, usecols=["url", "fonte", "data_pub", "titulo", "tipo"], low_memory=False).drop_duplicates("url").set_index("url")
    return [(float(sim[i]), urls[i], c.loc[urls[i]]) for i in top]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texto"); ap.add_argument("--titulo"); ap.add_argument("--ficheiro")
    ap.add_argument("--url"); ap.add_argument("--falha", type=int)
    ap.add_argument("--similares", nargs="?", const=5, type=int, metavar="K")
    a = ap.parse_args()
    titulo, texto, origem, extra = ler_entrada(a)

    print(f"\nDocumento: {origem}")
    print(f"Título   : {titulo[:110] or '(sem título)'}")
    print(f"Tamanho  : {len(texto)} caracteres")
    if extra:
        print(f"Contexto : rótulo do filtro no corpus = {extra['filtro']}; previsão do modelo FORA DA DOBRA (a da análise de falhas) = {extra['oof']}")
        print("           Este caso é do desenvolvimento, logo o modelo congelado abaixo já o viu no treino: a falha real é a fora da dobra.")

    alertas = []
    # 1. âmbito
    f = filtro_classificar({"titulo": titulo, "texto": texto, "seccao_meta": "", "seccao_url": ""})
    cont = contar(titulo, texto)
    print("\n[1] Âmbito (filtro de palavras-chave)")
    print("    expressões encontradas por tipo:", {k: v for k, v in cont.items() if v} or "nenhuma")
    if f["exclusao"]:
        print(f"    FORA DO ÂMBITO: {MOTIVOS.get(f['exclusao'], f['exclusao'])}")
        alertas.append("Documento fora do âmbito do sistema (notícias sobre eleições portuguesas): a classificação abaixo não é fiável.")
    else:
        print("    no âmbito" + (" (mas ambíguo: dois tipos com contagens próximas)" if f["ambiguo"] else ""))
        if f["ambiguo"]:
            alertas.append("Dois tipos de eleição aparecem com contagens próximas: o rótulo é incerto (categoria 5 do T9).")

    # 2. tipo
    print("\n[2] Tipo de eleição")
    regra = regra_palavras([texto])[0]
    modelo = carregar_modelo()
    ordem = tipo_pelo_modelo(modelo, texto)
    top, seg = ordem[0], ordem[1]
    corpo = contar("", texto)  # a regra M1 só olha para o corpo; o filtro dá mais peso ao título
    print(f"    regra de palavras-chave (M1): {regra}" + ("  (sem sinal no corpo: devolve a classe maioritária)" if not any(corpo.values()) else ""))
    print(f"    modelo SVM TF-IDF (M2)      : {top[0]}   margem sobre a 2.ª classe ({seg[0]}): {top[1] - seg[1]:.2f}")
    print("    pontuações do modelo        :", ", ".join(f"{c} {s:+.2f}" for c, s in ordem))
    if any(corpo.values()) and regra != top[0]:
        alertas.append(f"A regra ({regra}) e o modelo ({top[0]}) discordam: é o tipo de caso que a análise de falhas (T9) estudou; ler o texto.")
    if not any(corpo.values()):
        alertas.append("Nenhuma expressão de tipo no corpo (só, no máximo, no título): a regra devolve a classe maioritária e o modelo responde sem essa base.")
    if extra and extra["oof"] != extra["filtro"]:
        alertas.append(f"Falha do T9: fora da dobra o modelo previu {extra['oof']} e o filtro tinha {extra['filtro']}.")

    # 3. entidades
    print("\n[3] Entidades (extrator v1: partidos F1 0,919; candidatos F1 0,584 nas 110 notícias anotadas)")
    partidos, candidatos = entidades(texto)
    print("    partidos  :", ", ".join(partidos) or "nenhum")
    print("    candidatos:", ", ".join(candidatos) or "nenhum")
    if candidatos:
        alertas.append("Os candidatos têm precisão de 0,48: confirmar os nomes (líderes e primeiros-ministros contam como candidatos).")

    print("\n[4] Alertas")
    for x in alertas or ["nenhum"]:
        print("    -", x)
    if a.similares:
        print(f"\n[5] Notícias do desenvolvimento mais parecidas (pesquisa semântica, MiniLM)")
        for sim, url, r in similares(texto, a.similares):
            print(f"    {sim:.3f}  {r['fonte']:10s} {str(r['data_pub'])[:10]}  [{r['tipo']}]  {str(r['titulo'])[:75]}")
            print(f"           {url}")
    print()


if __name__ == "__main__":
    main()
