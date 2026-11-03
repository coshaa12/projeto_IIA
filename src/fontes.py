"""Jornais usados e regras para tirar do URL: é notícia? secção? data?

Os padrões vêm da sondagem de 2026-11-02 (ver docs/diario.md). A secção é
devolvida tal como aparece no URL; a normalização entre jornais (por exemplo
"poder" no DN e "politica" no Público) é decidida depois da sondagem.
"""

import re
from urllib.parse import urlsplit

FONTES = {
    "publico": "publico.pt",
    "expresso": "expresso.pt",
    "observador": "observador.pt",
    "dn": "dn.pt",
    "jn": "jn.pt",
    "rtp": "rtp.pt",
}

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
_ID_RTP = re.compile(r"_[a-z]\d{4,}$")


def normalizar_url(url):
    """URL sem esquema, 'www.', query string, '/amp' e barra final (chave de deduplicação)."""
    p = urlsplit(url)
    host = p.netloc.lower().removeprefix("www.")
    caminho = re.sub(r"/amp(?=/|$)", "", p.path).rstrip("/")
    return host + caminho


def _segmentos(url):
    return [s for s in urlsplit(url).path.split("/") if s]


def _publico(seg):
    # /2018/12/07/politica/noticia/slug-1853887
    if len(seg) >= 5 and all(s.isdigit() for s in seg[:3]):
        return True, seg[3], f"{seg[0]}-{seg[1]}-{seg[2]}"
    return False, None, None


def _expresso(seg):
    # /politica/2019-05-11-slug   (a secção pode ter mais de um nível)
    for i, s in enumerate(seg):
        m = _DATA_ISO.match(s)
        if m and i >= 1:
            return True, seg[0], "-".join(m.groups())
    return False, None, None


def _observador(seg):
    # /2019/07/22/slug  -> notícia, mas a secção NÃO está no URL
    # /opiniao/slug     -> artigo de opinião
    if len(seg) >= 4 and all(s.isdigit() for s in seg[:3]):
        return True, None, f"{seg[0]}-{seg[1]}-{seg[2]}"
    if len(seg) == 2 and seg[0] == "opiniao":
        return True, "opiniao", None
    return False, None, None


def _dn_jn(seg):
    # /poder/slug-11389707.html  ou  /nacional/interior/slug-10687137.html
    if seg and _ID_HTML.search(seg[-1]):
        return True, seg[0], None
    return False, None, None


def _rtp(seg):
    # /noticias/politica/slug_n1164124
    if len(seg) >= 3 and seg[0] == "noticias" and _ID_RTP.search(seg[-1]):
        return True, seg[1], None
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
    return _REGRAS[fonte](seg)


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
