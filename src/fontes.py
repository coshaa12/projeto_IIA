"""Jornais usados e regras para tirar do URL: é notícia? secção? data?

Os padrões vêm da sondagem de 2026-11-02 e, para os formatos antigos
(2015-2018), da revisão de 2026-11-03 (ver docs/diario.md). A secção é
devolvida tal como aparece no URL; a normalização entre jornais (por exemplo
"poder" no DN e "politica" no Público) é decidida depois da sondagem.
"""

import re
from urllib.parse import parse_qs, urlsplit

FONTES = {
    "publico": "publico.pt",
    "expresso": "expresso.pt",
    "observador": "observador.pt",
    "dn": "dn.pt",
    "jn": "jn.pt",
    "rtp": "rtp.pt",
}

# Domínios usados antes no mesmo jornal (o Expresso esteve em expresso.sapo.pt até 2017)
DOMINIOS_ANTIGOS = {"expresso": ["expresso.sapo.pt"]}
_HOST_EQUIV = {"expresso.sapo.pt": "expresso.pt"}

# Parâmetros que identificam a notícia nos URLs antigos (DN, JN, RTP): ?content_id=N, ?article=N
_PARAMS_ID = ("content_id", "article")

# Páginas de listagem, etiquetas, autores, etc. (não são notícias)
_PREFIXOS_EXCLUIDOS = ("tag", "tags", "seccao", "autores", "autor", "palavra",
                       "interativo", "play", "programa", "pesquisa", "search")

# Secções de notícias internacionais (D015). O Observador não tem secção no URL:
# as suas internacionais só saem com a secção dos metadados, no filtro.
SECCOES_INTERNACIONAIS = {"mundo", "internacional", "globo", "presidenciais-eua",
                          "rtpeuropa", "rtp-europa", "rtpeuropa-espanha"}

# Formatos sem texto de notícia (multimédia, galerias, vídeo, capas...); na
# validação do HTML (D013) eram a maioria das falhas de texto
SECCOES_SEM_TEXTO = {"multimedia", "galerias", "video", "capas", "newsletters",
                     "micro-sites", "live"}
# Desporto: eleições de clubes e "provas europeias" ficam fora do âmbito (D016)
SECCOES_DESPORTO = {"desporto", "desportos", "1a-liga", "benfica", "fc-porto", "sporting",
                    "modalidades", "tribuna", "mais-futebol"}

_VIDEO_RTP = re.compile(r"_v\d{4,}$")

_DATA_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-")
_ID_HTML = re.compile(r"-\d{5,}\.html$")
_ID_FINAL = re.compile(r"-\d{5,}$")
_ID_RTP = re.compile(r"_[a-z]\d{4,}$")


def normalizar_url(url):
    """URL sem esquema, 'www.', query string, '/amp' e barra final (chave de deduplicação).

    Exceção: nos URLs antigos o identificador da notícia está na query string
    (?content_id=N, ?article=N) e é mantido.
    """
    p = urlsplit(url)
    host = p.netloc.lower().removeprefix("www.")
    host = _HOST_EQUIV.get(host, host)
    caminho = re.sub(r"/amp(?=/|$)", "", p.path).rstrip("/")
    q = _query(url)
    for param in _PARAMS_ID:
        if param in q:
            return f"{host}{caminho}?{param}={q[param]}"
    return host + caminho


def _segmentos(url):
    return [s for s in urlsplit(url).path.split("/") if s]


def _query(url):
    return {k.lower(): v[0] for k, v in parse_qs(urlsplit(url).query).items()}


def _publico(seg, q):
    # /2018/12/07/politica/noticia/slug-1853887
    if len(seg) >= 5 and all(s.isdigit() for s in seg[:3]):
        return True, seg[3], f"{seg[0]}-{seg[1]}-{seg[2]}"
    # até 2016: /politica/noticia/slug-1718790 (sem data)
    if len(seg) == 3 and seg[1] == "noticia" and _ID_FINAL.search(seg[2]):
        return True, seg[0], None
    return False, None, None


def _expresso(seg, q):
    # /politica/2019-05-11-slug   (a secção pode ter mais de um nível)
    for i, s in enumerate(seg):
        m = _DATA_ISO.match(s)
        if m and i >= 1:
            return True, seg[0], "-".join(m.groups())
    return False, None, None


def _observador(seg, q):
    # /2019/07/22/slug  -> notícia, mas a secção NÃO está no URL
    # /opiniao/slug     -> artigo de opinião
    if len(seg) >= 4 and all(s.isdigit() for s in seg[:3]):
        return True, None, f"{seg[0]}-{seg[1]}-{seg[2]}"
    if len(seg) == 2 and seg[0] == "opiniao":
        return True, "opiniao", None
    return False, None, None


def _dn_jn(seg, q):
    # /poder/slug-11389707.html  ou  /nacional/interior/slug-10687137.html
    if seg and _ID_HTML.search(seg[-1]):
        return True, seg[0], None
    # até 2015/16: /inicio/globo/interior.aspx?content_id=4716254 (DN)
    #              /paginainicial/nacional/interior.aspx?content_id=4634275 (JN)
    if (len(seg) == 3 and seg[0] in ("inicio", "paginainicial")
            and seg[2].lower() == "interior.aspx" and "content_id" in q):
        return True, seg[1], None
    # JN desde 2024: /4076276905/slug (secção só nos metadados)
    if len(seg) == 2 and seg[0].isdigit() and len(seg[0]) >= 7:
        return True, None, None
    return False, None, None


def _rtp(seg, q):
    # /noticias/politica/slug_n1164124
    if len(seg) >= 3 and seg[0] == "noticias" and _ID_RTP.search(seg[-1]):
        return True, seg[1], None
    # até ~2018: /noticias/index.php?article=689152&... (secção só nos metadados)
    if seg == ["noticias", "index.php"] and "article" in q:
        return True, None, None
    return False, None, None


_REGRAS = {
    "publico": _publico,
    "expresso": _expresso,
    "observador": _observador,
    "dn": _dn_jn,
    "jn": _dn_jn,
    "rtp": _rtp,
}


def analisar_url(fonte, url):
    """Devolve (e_noticia, seccao, data_publicacao 'AAAA-MM-DD' ou None)."""
    seg = _segmentos(url)
    if not seg or seg[0] in _PREFIXOS_EXCLUIDOS:
        return False, None, None
    return _REGRAS[fonte](seg, _query(url))


def motivo_exclusao(url, seccao):
    """Motivo para excluir uma notícia antes de descarregar ("internacional",
    "desporto", "sem_texto") ou None se for para manter."""
    if seccao in SECCOES_INTERNACIONAIS:
        return "internacional"
    if seccao in SECCOES_DESPORTO or (seccao or "").startswith("futebol"):
        return "desporto"
    seg = _segmentos(url)
    if seccao in SECCOES_SEM_TEXTO or "embed" in seg or (seg and _VIDEO_RTP.search(seg[-1])):
        return "sem_texto"
    return None
