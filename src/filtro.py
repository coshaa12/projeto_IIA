"""Fase 2, passo 3: âmbito (D016) e tipo de eleição (D018). Primeira versão, simples.

Lê data/recolha/noticias.jsonl (src/descarregar.py) e, para cada notícia com
texto, conta as menções a cada tipo de eleição no título e no texto (o título
pesa mais) e procura sinais de eleições fora do âmbito (partidos, clubes,
ordens, sindicatos, estrangeiro). Não descarta nada: grava corpus.csv com o
tipo atribuído, as contagens e o motivo de exclusão, para se poder rever à mão.

As regras são para afinar com exemplos reais (ver docs/decisoes.md).

Uso:
    python -m src.filtro
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from src.fontes import SECCOES_INTERNACIONAIS
from src.pesquisa import sem_acentos

MIN_CARACTERES = 300  # como em src/validar_html.py
PESO_TITULO = 3

# Padrões aplicados a texto sem acentos e em minúsculas. As regionais vêm
# primeiro porque "legislativas regionais" não são legislativas.
TIPOS = {
    "regionais": r"(?:legislativas |eleicoes |eleicao )regionais|regionais d[aeo]s? (?:acores|madeira)"
                 r"|assembleia legislativa (?:regional|da madeira|dos acores)",
    "legislativas": r"legislativas(?! regionais)|eleicoes para a assembleia da republica",
    "presidenciais": r"presidenciais|eleicao presidencial|candidat\w* (?:a|as) presidencia da republica",
    "autarquicas": r"autarquica|eleicoes (?:locais|intercalares)",
    # "europeias" sozinho é também adjetivo ("bolsas europeias", "regras europeias", "competições europeias"):
    # com a palavra solta, ~1/3 das notícias rotuladas europeias não eram eleições (D023). Só conta
    # como eleição com um contexto que a nomeia: "as/nas/das europeias", "Europeias:", "europeias 2019"…
    "europeias": r"eleicoes (?:para o )?parlamento europeu|eleicoes europeias|eleicao europeia"
                 r"|\b(?:as|nas|das|pelas|nestas|desta?s?|para as) europeias\b|^europeias\b"
                 r"|\beuropeias(?::| -| 20\d\d| de 20\d\d)|(?:legislativas|autarquicas|presidenciais|regionais) e europeias",
}
TIPOS = {t: re.compile(p) for t, p in TIPOS.items()}

# Eleições fora do âmbito (D016): só se o título falar delas
FORA_AMBITO = re.compile(
    r"\bdiretas\b|\bdirectas\b|congresso|lideranca d[oa]|concelhia|distrital d[oa]|\bnucleo\b"
    r"|benfica|sporting|\bf\.?c\.? porto\b|clube|\bliga\b|federacao"
    r"|\bordem d[oa]s\b|bastonari|sindicato|reitor|universidade"
)
# Estruturas locais de partidos ("PSD-Lisboa", "PS/Porto", "CDS-Porto"). Só excluem se o título
# não nomear um tipo de eleição (senão a notícia é sobre essa eleição, ex.: "PSD-Madeira apoia Marcelo").
# O segundo elemento não pode ser outro partido (coligações: "PSD/CDS", "PCP/Bloco", "PSD-CDS").
_PARTIDOS = r"psd|ps|cds|pcp|be|bloco|pan|cdu|pp|livre|chega|il|verdes|mpt|pnr"
# Madeira e Açores ficam de fora: "PSD/Madeira" nas regionais é o partido, não uma estrutura interna.
ESTRUTURA_LOCAL = re.compile(rf"\b(?:psd|ps|cds|pcp|be)[-/](?!(?:{_PARTIDOS}|madeira|acores)\b)[a-z]{{3,}}")

# Eleições estrangeiras fora das secções internacionais (ex.: Observador, que não tem secção no URL)
ESTRANGEIRO = re.compile(
    r"\b(?:brasil|espanha|franca|alemanha|reino unido|eua|estados unidos|italia|grecia|catalunha"
    r"|angola|mocambique|cabo verde|venezuela|russia|ucrania|turquia|israel|india|argentina)\b"
    r"|trump|biden|bolsonaro|\blula\b|macron|merkel|putin|sanchez"
)
# Adjetivos de países: sinal mais fraco que o nome do país. Só valem se o título não tiver marcas
# portuguesas ("Presidenciais 2016 - Multinacional alemã…", "Passos e Costa recorrem a gurus brasileiros…").
ESTRANGEIRO_ADJ = re.compile(
    r"\b(?:britanic\w*|londrin\w*|frances\w*|espanhol\w*|espanhois|brasileir\w*|alema\w*"
    r"|italian\w*|norte-americano\w*|americano\w*|russ[oa]s?|catalao|catala\w*)\b"
)
MARCAS_PT = re.compile(
    r"portugal|portugues|\bpassos\b|\bcosta\b|marcelo|cavaco|\bpsd\b|\bps\b|\bcds|\bpcp\b"
    r"|bloco|(?:presidenciais|legislativas|autarquicas|europeias) 20\d\d"
)
# Outros países (D023). Evidência: títulos do corpus com eleições na Polónia, Timor-Leste, Áustria, Quénia,
# México, Hong Kong… rotuladas como legislativas/presidenciais. Só exclui se o título falar de eleição/voto,
# não tiver marcas portuguesas nem de emigrantes (votos da emigração) e não for sobre as europeias
# (as "europeias na Croácia" são eleições europeias, mantêm-se).
ESTRANGEIRO_PAIS = re.compile(
    r"\b(?:hong kong|taiwan|coreia|mexico|peru|chile|colombia|bolivia|equador|nigeria|guine|sao tome|timor"
    r"|irao|iraque|egito|polonia|hungria|holanda|belgica|suecia|noruega|finlandia|austria|suica|irlanda"
    r"|paquistao|tunisia|zimbabue|quenia|africa do sul|bulgaria|romenia|servia|kosovo|eslovenia|eslovaquia"
    r"|islandia|myanmar|tailandia|indonesia|afeganistao|siria|japao|australia|canada)\b"
)
ELEICAO_NO_TITULO = re.compile(r"eleic|presidenciais|legislativas|autarquicas|\bvot|urnas|candidat|referendo")
GUARDA_PAIS = re.compile(MARCAS_PT.pattern + r"|emigra|consulado|boletins|circulo|europeias")

# Secções que os jornais criam para uma eleição (rótulo de referência, D018)
SECCAO_ELEICAO = {
    "regionais": re.compile(r"madeira|acores|regionais"),
    "legislativas": re.compile(r"legislativas"),
    "presidenciais": re.compile(r"presidenciais(?!-eua)"),
    "autarquicas": re.compile(r"autarquicas"),
    "europeias": re.compile(r"europeias"),
}


def contar(titulo, texto):
    titulo, texto = sem_acentos(titulo or ""), sem_acentos(texto or "")
    return {t: PESO_TITULO * len(p.findall(titulo)) + len(p.findall(texto)) for t, p in TIPOS.items()}


def tipo_seccao(seccao):
    """Tipo de eleição pela secção própria do jornal (eleicoes-legislativas-2015...), ou None."""
    s = sem_acentos(str(seccao or ""))
    if not re.search(r"elei|legislativas|presidenciais|autarquicas|europeias|regionais", s):
        return None
    for tipo, p in SECCAO_ELEICAO.items():
        if p.search(s):
            return tipo
    return None


def classificar(r):
    contagens = contar(r["titulo"], r["texto"])
    ordenadas = sorted(contagens.values(), reverse=True)
    titulo = sem_acentos(r["titulo"] or "")
    seccao_meta = sem_acentos(str(r.get("seccao_meta") or "")).strip()

    if len(r["texto"]) < MIN_CARACTERES:
        motivo = "texto_curto"
    elif seccao_meta in SECCOES_INTERNACIONAIS:
        motivo = "internacional"
    elif ordenadas[0] == 0:
        motivo = "sem_tipo"
    elif FORA_AMBITO.search(titulo):
        motivo = "fora_ambito"
    elif (ESTRUTURA_LOCAL.search(titulo) and "eleic" in titulo
          and not any(p.search(titulo) for p in TIPOS.values())):
        motivo = "fora_ambito"
    elif (ESTRANGEIRO.search(titulo)
          or (ESTRANGEIRO_ADJ.search(titulo) and not MARCAS_PT.search(titulo))
          or (ESTRANGEIRO_PAIS.search(titulo) and ELEICAO_NO_TITULO.search(titulo)
              and not GUARDA_PAIS.search(titulo))):
        motivo = "estrangeiro"
    else:
        motivo = None

    tipo = max(contagens, key=contagens.get) if ordenadas[0] else None
    return {
        "tipo": tipo,
        # dois tipos com contagens próximas: decisão pendente (D018)
        "ambiguo": bool(ordenadas[0]) and ordenadas[1] * 2 >= ordenadas[0],
        # só as não ambíguas entram na classificação supervisionada; as outras ficam para tópicos, picos e entidades
        "para_classificacao": motivo is None and not (bool(ordenadas[0]) and ordenadas[1] * 2 >= ordenadas[0]),
        "tipo_seccao": tipo_seccao(r.get("seccao_url")) or tipo_seccao(r.get("seccao_meta")),
        "exclusao": motivo,
        **{f"n_{t}": n for t, n in contagens.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=Path("data/recolha"))
    args = ap.parse_args()

    df = pd.read_json(args.pasta / "noticias.jsonl", lines=True)
    df = df[df["estado"] == "ok"].reset_index(drop=True)
    df = df.join(pd.DataFrame([classificar(r) for r in df.to_dict("records")]))
    df.drop(columns=["texto"]).to_csv(args.pasta / "corpus.csv", index=False)

    print(df["exclusao"].fillna("no_ambito").value_counts().to_string())
    dentro = df[df["exclusao"].isna()]
    print(pd.crosstab(dentro["tipo"], dentro["ambiguo"], margins=True).to_string())
    com_seccao = dentro.dropna(subset=["tipo_seccao"])
    if len(com_seccao):
        print(f"Concordância com a secção do jornal: {(com_seccao['tipo'] == com_seccao['tipo_seccao']).mean():.0%}"
              f" ({len(com_seccao)} notícias)")


if __name__ == "__main__":
    main()
