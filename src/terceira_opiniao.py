"""Terceira opinião às cegas sobre as notícias em que a primeira e a segunda opinião discordam (D029).

Parte de data/avaliacao_filtro/segunda_opiniao_resultado.csv (python -m src.comparar_segunda). Cada notícia
em que as duas respostas (âmbito + tipo) diferem vai para um dos dois anotadores que ainda não a viram, com
cargas iguais (±1), misturada e sem dizer o subgrupo, o filtro nem as respostas anteriores. Gera, em data/recolha/:
  terceira_opiniao_<nome>.csv   ficheiro a preencher (mesmas colunas e o guia de docs/guia_anotacao.md)
  terceira_opiniao_chave.csv    chave (id, subgrupo, anotador original, segundo, terceiro); não anotar

Uso:
    python -m src.terceira_opiniao
"""

import argparse
from pathlib import Path

import pandas as pd

SEMENTE = 42
ANOTADORES = ["david", "diogo", "goncalo", "joao"]
COLUNAS_CEGAS = ["id", "fonte", "data_pub", "titulo", "inicio_texto", "link_arquivo"]
A_PREENCHER = ["no_ambito_real(s/n)", "tipo_real", "notas"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_filtro"))
    args = ap.parse_args()

    destinos = [args.recolha / f"terceira_opiniao_{n}.csv" for n in ANOTADORES]
    for f in destinos:
        if f.exists() and pd.read_csv(f, keep_default_na=False)[A_PREENCHER[0]].astype(str).str.strip().ne("").any():
            raise SystemExit(f"{f} já tem linhas preenchidas: não reescrevo nada.")

    d = pd.read_csv(args.pasta / "segunda_opiniao_resultado.csv", keep_default_na=False)
    d = d[~d["concordam"].astype(str).eq("True")].reset_index(drop=True)
    carga = {n: 0 for n in ANOTADORES}
    terceiros = {}
    for i, r in d.sample(frac=1, random_state=SEMENTE).iterrows():
        elegiveis = [n for n in ANOTADORES if n not in (r["anotador_original"], r["segundo_anotador"])]
        melhor = min(elegiveis, key=lambda n: (carga[n], ANOTADORES.index(n)))
        carga[melhor] += 1
        terceiros[i] = melhor
    d["terceiro_anotador"] = pd.Series(terceiros)

    chave = pd.read_csv(args.recolha / "revisao.csv", keep_default_na=False)[COLUNAS_CEGAS]
    d = d[["id", "subgrupo", "anotador_original", "segundo_anotador", "terceiro_anotador"]].merge(chave, on="id")
    d[["id", "subgrupo", "anotador_original", "segundo_anotador", "terceiro_anotador"]].to_csv(
        args.recolha / "terceira_opiniao_chave.csv", index=False)
    for nome, f in zip(ANOTADORES, destinos):
        parte = d[d["terceiro_anotador"] == nome].sample(frac=1, random_state=SEMENTE)
        parte[COLUNAS_CEGAS].assign(**{c: "" for c in A_PREENCHER}).to_csv(f, index=False)

    print(f"{len(d)} notícias: {d['subgrupo'].value_counts().to_dict()}")
    print(d["terceiro_anotador"].value_counts().to_dict())
    print("Nunca um anotador que já a viu:", bool(
        (d["terceiro_anotador"] != d["anotador_original"]).all() and (d["terceiro_anotador"] != d["segundo_anotador"]).all()))


if __name__ == "__main__":
    main()
