"""Fase 2, passo 2: descarregar o HTML arquivado e extrair a notícia (D013, D019).

Lê data/recolha/candidatos.csv (src/pesquisa.py) e, para cada notícia, obtém
o HTML arquivado e aplica src/noticia.py. O HTML não é guardado (~650 KB por
página): só o resultado da extração, uma linha JSON por notícia. Notícias
publicadas fora de 2015-2024 ficam registadas sem texto.

É retomável: as notícias já presentes no ficheiro de saída (incluindo as que
falharam) são saltadas. Pode ser interrompido com Ctrl+C a qualquer momento.
Não deve correr ao mesmo tempo que src/pesquisa.py (partilham o limite de
pedidos por IP).

Uso:
    python -m src.descarregar                       # notícias que passam o pré-filtro
    python -m src.descarregar --limite 50           # teste rápido
    python -m src.descarregar --rejeitadas 200      # amostra de rejeitadas (revocação, D019)
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from src.arquivo import html_arquivado
from src.noticia import extrair
from src.pesquisa import PERIODO

SEMENTE = 42
TRABALHADORES = 10
PEDIDOS_POR_MINUTO = 200  # limite da API: 250 por minuto e por IP
LOTE = 300  # ao interromper perde-se no máximo um lote


_trinco = threading.Lock()
_proximo = 0.0


def _esperar_vez():
    """Limitador global: espaça os pedidos de todos os trabalhadores (o teste com
    3 trabalhadores sem limitador chegou a 280 pedidos/min)."""
    global _proximo
    with _trinco:
        agora = time.monotonic()
        espera = max(0.0, _proximo - agora)
        _proximo = max(agora, _proximo) + 60 / PEDIDOS_POR_MINUTO
    time.sleep(espera)


def processar(r):
    base = {"fonte": r.fonte, "url": r.url, "url_norm": r.url_norm, "tstamp": r.tstamp,
            "titulo_pesquisa": r.titulo, "seccao_url": r.seccao_url, "termos": r.termos}
    _esperar_vez()
    try:
        html = html_arquivado(r.tstamp, r.url)
    except Exception as e:  # erro persistente depois das novas tentativas
        return {**base, "estado": f"erro: {e}"[:200]}
    if html is None:
        return {**base, "estado": "sem_html"}
    info = extrair(html)
    if info is None:
        return {**base, "estado": "sem_texto"}
    data_pub = info["data_pub"] or (r.data_pub_url if isinstance(r.data_pub_url, str) else None)
    if data_pub and not PERIODO[0] <= int(data_pub[:4]) <= PERIODO[1]:
        return {**base, "estado": "fora_periodo", "data_pub": data_pub}
    return {**base, "estado": "ok", **info, "data_pub": data_pub}


def ja_feitas(saida):
    if not saida.exists():
        return set()
    with saida.open() as f:
        return {json.loads(linha)["url_norm"] for linha in f if linha.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=Path("data/recolha"))
    ap.add_argument("--limite", type=int, help="processa só as primeiras N (teste)")
    ap.add_argument("--rejeitadas", type=int, metavar="N",
                    help="em vez das que passam o pré-filtro, uma amostra de N rejeitadas, "
                         "estratificada por jornal (D019)")
    args = ap.parse_args()

    df = pd.read_csv(args.pasta / "candidatos.csv")
    df = df[df["exclusao"].isna()]
    if args.rejeitadas:
        rej = df[~df["pre_filtro"]]
        por_fonte = args.rejeitadas // rej["fonte"].nunique()
        df = rej.groupby("fonte").sample(por_fonte, random_state=SEMENTE)
        saida = args.pasta / "rejeitadas.jsonl"
    else:
        df = df[df["pre_filtro"]]
        saida = args.pasta / "noticias.jsonl"

    feitas = ja_feitas(saida)
    pendentes = [r for r in df.itertuples() if r.url_norm not in feitas]
    if args.limite:
        pendentes = pendentes[:args.limite]
    print(f"{len(feitas)} já feitas, {len(pendentes)} por fazer -> {saida}", flush=True)

    inicio, feitas_agora = time.time(), 0
    with ThreadPoolExecutor(TRABALHADORES) as ex, saida.open("a") as f:
        for i in range(0, len(pendentes), LOTE):
            for res in ex.map(processar, pendentes[i:i + LOTE]):
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            feitas_agora += len(pendentes[i:i + LOTE])
            ritmo = feitas_agora / (time.time() - inicio)
            falta = (len(pendentes) - feitas_agora) / ritmo / 3600
            print(f"{feitas_agora}/{len(pendentes)} ({ritmo * 60:.0f}/min, faltam ~{falta:.1f} h)",
                  flush=True)

    estados = pd.read_json(saida, lines=True)["estado"].str.split(":").str[0].value_counts()
    print(estados.to_string())


if __name__ == "__main__":
    main()
