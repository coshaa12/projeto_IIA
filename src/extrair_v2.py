"""T8: extrator v2 (D048). POSTERIOR AOS DADOS e otimista: as regras vieram da análise de erros da v1 (src/extrair.py,
congelada, sha256 2d70764c...). A v1 não é alterada; esta versão importa dela o que não muda.

Duas mudanças, e só estas (D048):
  1. Partidos: o dicionário ganha JPP, MAS, PTP, PCTP/MRPP, Volt, NC, Ergue-te, ND, PLS e (A)TUA (partidos da lista do
     Tribunal Constitucional que a v1 não tinha) e "Aliança" passa a reconhecer-se também sozinho.
  2. Candidatos: a lista de figuras só conta um nome se a frase onde aparece tiver uma palavra de candidatura.
O resto (spaCy dos partidos, contexto dos candidatos, normalização, corte do texto) é o da v1.

Usa-se através de src/avaliar_extracao_v2.py; as chaves devolvidas por `extrair` são as da v1.
"""

import re

from src.extrair import CANDIDATURA, FIGURAS_RE, PARTIDOS as PARTIDOS_V1, candidatos_contexto

# sigla -> (padrão sensível a maiúsculas, padrão por extenso sem distinção de caixa). None = não existe.
PARTIDOS = dict(PARTIDOS_V1)
PARTIDOS["Aliança"] = (r"(?<=[a-zà-ú,;] )Aliança\b(?! Democr| Atl)", r"\bPartido Alian[çc]a\b")
PARTIDOS.update({
    "JPP": (r"\bJPP\b", r"\bJuntos pelo Povo\b"),
    "MAS": (r"\bMAS\b", r"\bMovimento Alternativa Socialista\b"),
    "PTP": (r"\bPTP\b", r"\bPartido Trabalhista Portugu[êe]s\b"),
    "PCTP/MRPP": (r"\bPCTP\b|\bMRPP\b", r"\bPartido Comunista dos Trabalhadores Portugueses\b"),
    "Volt": (r"\bVOLT\b|(?<=[a-zà-ú,;] )Volt\b", r"\bVolt Portugal\b"),
    "NC": (r"\bNC\b", r"\bN[óo]s,? Cidad[ãa]os\b"),
    "Ergue-te": (r"\bErgue-te\b", None),
    "ND": (r"\bNova Direita\b", None),
    "PLS": (r"\bPLS\b", r"\bPartido Liberal Social\b"),
    "(A)TUA": (r"\(A\)TUA", None),
})


def partidos_dicionario(texto):
    achados = set()
    for sigla, (maius, extenso) in PARTIDOS.items():
        if (maius and re.search(maius, texto)) or (extenso and re.search(extenso, texto, flags=re.I)):
            achados.add(sigla)
    return sorted(achados)


def _sigla_org(texto):
    ps = partidos_dicionario(texto)
    return ps[0] if len(ps) == 1 else None


def candidatos_figuras(texto, doc):
    """Figuras conhecidas, só se a frase em que aparecem tem palavra de candidatura (regra 2 da D048)."""
    frases = [(s.start_char, s.end_char) for s in doc.sents]
    achados = set()
    for m in FIGURAS_RE.finditer(texto):
        for a, b in frases:
            if a <= m.start() < b:
                if CANDIDATURA.search(texto[a:b]):
                    achados.add(m.group())
                break
    return sorted(achados)


def extrair(texto, nlp):
    doc = nlp(texto[:20000])
    return {
        "partidos_dic": partidos_dicionario(texto),
        "partidos_spacy": sorted({p for p in (_sigla_org(e.text) for e in doc.ents if e.label_ == "ORG") if p}),
        "cand_contexto": candidatos_contexto(doc),
        "cand_figuras": candidatos_figuras(texto, doc),
    }
