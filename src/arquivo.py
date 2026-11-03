"""Cliente mínimo da API de pesquisa de texto do Arquivo.pt.

Documentação: https://github.com/arquivo/pwa-technologies/wiki/Arquivo.pt-API
Limite observado (cabeçalho RateLimit-Policy): 250 pedidos por minuto e por IP.
"""

import time

import requests

URL_PESQUISA = "https://arquivo.pt/textsearch"
URL_REPLAY = "https://arquivo.pt/noFrame/replay"
MAX_ITENS_POR_PAGINA = 500  # a API devolve no máximo 500 resultados por pedido
MAX_PAGINAS = 31  # a partir do offset ~15 500 a API devolve 0 itens (teste de 2026-11-03)
PAUSA_ENTRE_PEDIDOS = 0.3  # segundos; fica abaixo das 250 pedidos/minuto
TENTATIVAS = 4

_sessao = requests.Session()
_sessao.headers["User-Agent"] = "projeto_IIA (UMinho, MIA) - investigacao academica"


def _get(url, params=None, como="json"):
    """GET com pausa fixa e novas tentativas (backoff) em 429 e erros 5xx.

    `como`: "json", "texto" ou "bytes" (corpo da resposta sem descodificar).
    """
    for tentativa in range(TENTATIVAS):
        time.sleep(PAUSA_ENTRE_PEDIDOS)
        try:
            r = _sessao.get(url, params=params, timeout=60)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            return {"json": r.json, "texto": lambda: r.text, "bytes": lambda: r.content}[como]()
        if r is not None and r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
        time.sleep(2 ** (tentativa + 1))
    raise RuntimeError(f"Falhou após {TENTATIVAS} tentativas: {url} {params}")


def paginas(termo, site, ano_inicio, ano_fim, max_paginas=MAX_PAGINAS):
    """Gerador: devolve (itens, n_estimado) página a página, por ordem de relevância.

    Atenção: o filtro from/to é sobre a data de *recolha* pelo Arquivo.pt,
    não sobre a data de publicação da notícia.

    Usa dedupValue=1 para receber uma só versão por URL (por omissão a API
    devolve 2 versões de cada URL). Para quando uma página vem incompleta.
    """
    params = {
        "q": termo,
        "siteSearch": site,
        "from": f"{ano_inicio}0101000000",
        "to": f"{ano_fim}1231235959",
        "type": "html",
        "maxItems": MAX_ITENS_POR_PAGINA,
        "dedupValue": 1,
        "fields": "title,originalURL,tstamp,linkToExtractedText",
    }
    for pagina in range(max_paginas):
        params["offset"] = pagina * MAX_ITENS_POR_PAGINA
        dados = _get(URL_PESQUISA, params)
        itens = dados.get("response_items", [])
        yield itens, dados.get("estimated_nr_results")
        if len(itens) < MAX_ITENS_POR_PAGINA:
            break


def pesquisar(termo, site, ano_inicio, ano_fim, max_paginas=1):
    """Pesquisa `termo` nas páginas de `site` arquivadas entre os dois anos.

    Devolve (resultados, n_estimado). Ver `paginas`.
    """
    resultados, n_estimado = [], None
    for itens, n_est in paginas(termo, site, ano_inicio, ano_fim, max_paginas):
        if n_estimado is None:
            n_estimado = n_est
        resultados.extend(itens)
    return resultados, n_estimado


def texto_extraido(link):
    """Texto simples que o Arquivo.pt extraiu da página (inclui menus e ruído).

    Devolve None se o Arquivo.pt não tiver texto extraído para a página (404).
    """
    try:
        return _get(link, como="texto")
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise


def html_arquivado(tstamp, url):
    """HTML original da página tal como foi arquivada (modo `id_`, sem a barra do Arquivo.pt).

    Muitas páginas não têm texto extraído (ver docs/decisoes.md, D013), mas o HTML existe.
    Devolve None se a versão não existir (404).
    """
    try:
        conteudo = _get(f"{URL_REPLAY}/{tstamp}id_/{url}", como="bytes")
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise
    # Os cabeçalhos nem sempre indicam a codificação; páginas antigas podem vir em Latin-1
    try:
        return conteudo.decode("utf-8")
    except UnicodeDecodeError:
        return conteudo.decode("cp1252", errors="replace")
