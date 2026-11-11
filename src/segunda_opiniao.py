"""Segunda opinião às cegas sobre as notícias que mais pesam nas estimativas do filtro (D029).

Seleciona, a partir de data/avaliacao_filtro/verdade.csv (python -m src.verdade), só notícias anotadas por
uma pessoa (as comuns já têm quatro opiniões):
  - A_positivas  as rejeitadas pelo pré-filtro que o anotador marcou como eleição (estimam as perdas do pré-filtro)
  - C_erros      as classificadas pelo filtro em que o anotador discorda (âmbito ou tipo)
  - C_certas     amostra ao acaso, do mesmo tamanho, das classificadas em que o anotador concorda com o filtro
                 (sem elas, a segunda opinião só veria erros e tenderia a confirmá-los)

Cada notícia vai para um anotador diferente do original, com cargas iguais (±1), misturada e sem dizer o
subgrupo, o filtro nem o primeiro anotador. Gera, em data/recolha/:
  segunda_opiniao_<nome>.csv   ficheiro a preencher (mesmas colunas e guia de docs/guia_anotacao.md)
  segunda_opiniao_chave.csv    chave (id, subgrupo, anotador original, anotador da segunda opinião); não anotar

Uso:
    python -m src.segunda_opiniao
"""

import argparse
from pathlib import Path

import pandas as pd

SEMENTE = 42
ANOTADORES = ["david", "diogo", "goncalo", "joao"]
COLUNAS_CEGAS = ["id", "fonte", "data_pub", "titulo", "inicio_texto", "link_arquivo"]
A_PREENCHER = ["no_ambito_real(s/n)", "tipo_real", "notas"]


def selecionar(verdade):
    v = verdade[verdade["n_respostas"] == 1].copy()
    a = v[(v["grupo"] == "A_rejeitada_pre_filtro") & (v["real_ambito"] == "s")].assign(subgrupo="A_positivas")
    c = v[v["grupo"] == "C_corpus_classificacao"].copy()
    certa = (c["real_ambito"] == "s") & (c["real_tipo"] == c["filtro_tipo"])
    erros = c[~certa].assign(subgrupo="C_erros")
    certas = c[certa].sample(n=len(erros), random_state=SEMENTE).assign(subgrupo="C_certas")
    return pd.concat([a, erros, certas], ignore_index=True)


def atribuir(sel):
    """Segundo anotador: diferente do original, escolhendo o de menor carga (desempate por ordem fixa)."""
    carga = {n: 0 for n in ANOTADORES}
    segundos = []
    for r in sel.sample(frac=1, random_state=SEMENTE).itertuples():
        melhor = min((n for n in ANOTADORES if n != r.anotador), key=lambda n: (carga[n], ANOTADORES.index(n)))
        carga[melhor] += 1
        segundos.append((r.Index, melhor))
    return pd.Series(dict(segundos)).reindex(sel.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_filtro"))
    args = ap.parse_args()

    destinos = [args.recolha / f"segunda_opiniao_{n}.csv" for n in ANOTADORES]
    for f in destinos:
        if f.exists() and pd.read_csv(f, keep_default_na=False)[A_PREENCHER[0]].astype(str).str.strip().ne("").any():
            raise SystemExit(f"{f} já tem linhas preenchidas: não reescrevo nada.")

    verdade = pd.read_csv(args.pasta / "verdade.csv", keep_default_na=False)
    if (verdade["origem"] == "sem_decisao").any():
        raise SystemExit("há notícias comuns sem decisão (data/recolha/desempate.csv): resolver primeiro")
    sel = selecionar(verdade)
    sel["segundo_anotador"] = atribuir(sel)
    chave = pd.read_csv(args.recolha / "revisao.csv", keep_default_na=False)[COLUNAS_CEGAS]
    sel = sel[["id", "subgrupo", "anotador", "segundo_anotador"]].merge(chave, on="id")

    sel[["id", "subgrupo", "anotador", "segundo_anotador"]].rename(
        columns={"anotador": "anotador_original"}).to_csv(args.recolha / "segunda_opiniao_chave.csv", index=False)
    for nome, f in zip(ANOTADORES, destinos):
        parte = sel[sel["segundo_anotador"] == nome].sample(frac=1, random_state=SEMENTE)
        parte[COLUNAS_CEGAS].assign(**{c: "" for c in A_PREENCHER}).to_csv(f, index=False)

    print(f"{len(sel)} notícias: {sel['subgrupo'].value_counts().to_dict()}")
    print(pd.crosstab(sel["segundo_anotador"], sel["subgrupo"], margins=True).to_string())
    print("Nunca o anotador original:", bool((sel["segundo_anotador"] != sel["anotador"]).all()))


if __name__ == "__main__":
    main()
