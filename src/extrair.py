"""T8: extração de partidos e candidatos por notícia (D032, D039).

Dois métodos por tarefa, para comparar:
  partidos    "dicionario"  expressões regulares com siglas (sensíveis a maiúsculas) e designações por extenso
              "spacy"       entidades ORG do spaCy normalizadas para a sigla (só as que o dicionário reconhece)
  candidatos  "contexto"    pessoas (PER do spaCy) em frases com palavras de candidatura
              "figuras"     lista (à mão) de líderes e candidatos nacionais conhecidos; só nomes completos
Os métodos desenvolvem-se nas 30 notícias de data/extracao/desenvolvimento.csv. A avaliação só se faz com as
anotações do grupo (src/avaliar_extracao.py, por escrever depois de chegarem).

Uso:
    python -m src.extrair --desenvolvimento        # corre nas 30 e imprime as extrações com o contexto
"""

import argparse
import re
from pathlib import Path

import pandas as pd

# --- partidos ------------------------------------------------------------------------------------------------
# sigla -> (padrão sensível a maiúsculas, padrão por extenso sem distinção de caixa). None = não existe.
PARTIDOS = {
    "PS": (r"\bPS\b", r"\bPartido Socialista\b|\bsocialistas?\b"),
    "PSD": (r"\bPSD\b", r"\bPartido Social[- ]Democrata\b|\bsociais[- ]democratas?\b"),
    "CDS-PP": (r"\bCDS(?:-PP)?\b", r"\bCentro Democr[áa]tico e Social\b"),
    "PCP": (r"\bPCP\b", r"\bPartido Comunista Portugu[êe]s\b|\bcomunistas?\b"),
    "BE": (r"\bBE\b", r"\bBloco de Esquerda\b|\bbloquistas?\b"),
    "CDU": (r"\bCDU\b", r"\bColiga[çc][ãa]o Democr[áa]tica Unit[áa]ria\b"),
    "Chega": (r"\bCHEGA\b|(?<=[a-zà-ú,;] )Chega\b|(?<=\()Chega\b", None),
    "IL": (r"\bIL\b", r"\bIniciativa Liberal\b"),
    "Livre": (r"\bLIVRE\b|(?<=[a-zà-ú,;] )Livre\b", None),
    "PAN": (r"\bPAN\b", r"\bPessoas[- ]Animais[- ]Natureza\b"),
    "PEV": (r"\bPEV\b", r"\bPartido Ecologista\b|\bOs Verdes\b"),
    "AD": (r"\bAD\b", r"\bAlian[çc]a Democr[áa]tica\b"),
    "Aliança": (None, r"\bPartido Alian[çc]a\b"),
    "PPM": (r"\bPPM\b", r"\bPartido Popular Mon[áa]rquico\b"),
    "MPT": (r"\bMPT\b", r"\bPartido da Terra\b"),
    "RIR": (r"\bRIR\b", None),
    "ADN": (r"\bADN\b", r"\bAlternativa Democr[áa]tica Nacional\b"),
    "PDR": (r"\bPDR\b", r"\bPartido Democr[áa]tico Republicano\b"),
}


def partidos_dicionario(texto):
    achados = set()
    for sigla, (maius, extenso) in PARTIDOS.items():
        if (maius and re.search(maius, texto)) or (extenso and re.search(extenso, texto, flags=re.I)):
            achados.add(sigla)
    return sorted(achados)


# --- candidatos ----------------------------------------------------------------------------------------------
CANDIDATURA = re.compile(r"\bcandidat\w*|\brecandidat\w*|\bcabe[çc]a[- ]de[- ]lista\b|\bconcorr\w+\b", re.I)
RUIDO_PER = re.compile(r"^(Decidi|Sondagens?\b|Casa\b|Junta\b|C[âa]mara\b|Governo\b|Presid[êe]ncia\b|Assembleia\b|Partido\b)")
SIGLA_COLADA = re.compile(r"^(?:(?:PS|PSD|CDS(?:-PP)?|PCP|BE|CDU|PAN|IL|AD|PEV)\s+)+")


def normalizar(nomes):
    """Funde formas do mesmo nome (a mais curta contida na mais longa) e fica com a mais completa."""
    nomes = sorted({n.strip() for n in nomes if len(n.split()) >= 2}, key=lambda n: -len(n))
    finais = []
    for n in nomes:
        if not any(n in f for f in finais):
            finais.append(n)
    return sorted(finais)


def candidatos_contexto(doc):
    achados = []
    for sent in doc.sents:
        if not CANDIDATURA.search(sent.text):
            continue
        for e in sent.ents:
            if e.label_ == "PER" and not RUIDO_PER.search(e.text):
                achados.append(SIGLA_COLADA.sub("", e.text))
    return normalizar(achados)


# Líderes e candidatos nacionais conhecidos (lista à mão, 2015-2025; por completar com as 30 de desenvolvimento)
FIGURAS = [
    "António Costa", "Pedro Passos Coelho", "Paulo Portas", "Catarina Martins", "Jerónimo de Sousa", "Assunção Cristas",
    "Rui Rio", "André Ventura", "Rui Rocha", "Inês de Sousa Real", "Rui Tavares", "Luís Montenegro", "Pedro Nuno Santos",
    "Paulo Raimundo", "Mariana Mortágua", "Marcelo Rebelo de Sousa", "Sampaio da Nóvoa", "Maria de Belém", "Marisa Matias",
    "Edgar Silva", "Paulo de Morais", "Henrique Neto", "Vitorino Silva", "Ana Gomes", "João Ferreira", "Tiago Mayan Gonçalves",
    "Francisco Rodrigues dos Santos", "Pedro Santana Lopes", "Joacine Katar Moreira", "Carlos Moedas", "Fernando Medina",
    "Rui Moreira", "Miguel Albuquerque", "Alberto João Jardim", "José Manuel Bolieiro", "Vasco Cordeiro", "Carlos César",
    "Cecília Meireles", "Nuno Melo", "José Luís Carneiro",
]
FIGURAS_RE = re.compile("|".join(re.escape(f) for f in FIGURAS))


def candidatos_figuras(texto):
    return sorted(set(FIGURAS_RE.findall(texto)))


# --- execução ------------------------------------------------------------------------------------------------
def extrair(texto, nlp):
    doc = nlp(texto[:20000])
    return {
        "partidos_dic": partidos_dicionario(texto),
        "partidos_spacy": sorted({p for p in (_sigla_org(e.text) for e in doc.ents if e.label_ == "ORG") if p}),
        "cand_contexto": candidatos_contexto(doc),
        "cand_figuras": candidatos_figuras(texto),
    }


def _sigla_org(texto):
    ps = partidos_dicionario(texto)
    return ps[0] if len(ps) == 1 else None


def main():
    import spacy
    ap = argparse.ArgumentParser()
    ap.add_argument("--desenvolvimento", action="store_true")
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/extracao"))
    args = ap.parse_args()
    nlp = spacy.load("pt_core_news_sm", disable=["lemmatizer"])
    d = pd.read_csv(args.pasta / "desenvolvimento.csv")
    texto = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]]
    d = d.merge(texto, on="url", how="left")
    for r in d.itertuples():
        x = extrair(r.texto or "", nlp)
        print(f"\n[{r.tipo} | {r.fonte} | {r.data_pub}] {r.titulo[:90]}")
        for k, v in x.items():
            print(f"   {k:15s} {v}")


if __name__ == "__main__":
    main()
