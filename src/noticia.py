"""Extração de título, texto, secção e data a partir do HTML arquivado de uma notícia.

O texto principal e a data vêm do trafilatura (remove menus, partilhas, "Mais
populares", etc.). A secção vem dos metadados da página (article:section ou
articleSection em JSON-LD) e, no Observador antigo, do item de menu ativo.
A secção do URL (src/fontes.py) fica numa coluna à parte; a escolha do rótulo
final e o mapeamento para classes comuns são decididos depois (ver docs/).
"""

import html as html_lib
import json
import logging
import re

import trafilatura

logging.getLogger("trafilatura").setLevel(logging.ERROR)
logging.getLogger("htmldate").setLevel(logging.ERROR)

_META_SECCAO = re.compile(
    r'<meta[^>]+(?:property|name)="article:section"[^>]*content="([^"]+)"'
    r'|<meta[^>]+content="([^"]+)"[^>]*(?:property|name)="article:section"')
_LD_SECCAO = re.compile(r'"articleSection"\s*:\s*("(?:[^"\\]|\\.)*"|\[[^\]]*\])')
# Observador (tema WordPress antigo): <li class="... current-post-parent ..."><a href=".../seccao/mundo/">Mundo
_MENU_ATIVO = re.compile(r'current-post-parent[^"]*"\s*><a[^>]*>([^<]+)')


def _seccao_meta(html):
    m = _LD_SECCAO.search(html)
    if m:
        valor = json.loads(m.group(1))
        if isinstance(valor, list):
            valor = valor[0] if valor else ""
        valor = html_lib.unescape(valor).strip()
        if valor:
            return valor
    for padrao in (_META_SECCAO, _MENU_ATIVO):
        m = padrao.search(html)
        if m:
            valor = html_lib.unescape(next(g for g in m.groups() if g)).strip()
            if valor:
                return valor
    return None


def extrair(html):
    """Devolve dict com titulo, texto, seccao_meta e data_pub ('AAAA-MM-DD'), ou None se não houver texto."""
    texto = trafilatura.extract(html, favor_precision=True, include_comments=False,
                                include_tables=False)
    if not texto:
        return None
    meta = trafilatura.extract_metadata(html)
    return {
        "titulo": meta.title if meta else None,
        "texto": texto,
        "seccao_meta": _seccao_meta(html),
        "data_pub": meta.date if meta else None,
    }
