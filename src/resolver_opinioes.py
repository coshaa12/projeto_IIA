"""Resposta final das notícias com três opiniões (D034): maioria entre a primeira, a segunda e a terceira.

Lê data/recolha/terceira_opiniao_<nome>_feito.csv (os que faltam são indicados), a chave terceira_opiniao_chave.csv
e data/avaliacao_filtro/segunda_opiniao_resultado.csv. Tipos com gralhas são normalizados como em
src/comparar_segunda.py (ficheiros intactos, normalizações impressas).

Duas maiorias, porque servem a perguntas diferentes:
  final_ambito  maioria do âmbito (s/n) das três; existe sempre (3 respostas, 2 valores). Serve a revocação.
  final         maioria da resposta completa (âmbito + tipo); vazia se as três forem diferentes
                (então decide o grupo, escrevendo em data/recolha/desempate_terceira.csv: id,resposta).

Saída: data/avaliacao_filtro/opiniao_final.csv (uma linha por notícia entregue).

Uso:
    python -m src.resolver_opinioes
"""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from src.comparar_segunda import normalizar_tipo
from src.verdade import ANOTADORES, COL_AMBITO, COL_TIPO


def ler(recolha, nome, avisos):
    f = pd.read_csv(recolha / f"terceira_opiniao_{nome}_feito.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    a = f[COL_AMBITO].str.strip().str.lower()
    if not a.isin(["s", "n"]).all():
        raise SystemExit(f"{nome}: há respostas s/n inválidas ou em branco")
    tipos = [normalizar_tipo(t, avisos, nome, i) for t, i in zip(f[COL_TIPO], f["id"])]
    resp = ["n" if x == "n" else f"s:{t}" for x, t in zip(a, tipos)]
    if any(x.endswith(":") for x in resp) or any(x == "n" and t for x, t in zip(a, tipos)):
        raise SystemExit(f"{nome}: há 's' sem tipo ou 'n' com tipo")
    return pd.DataFrame({"id": f["id"].astype(int), "terceiro_anotador": nome, "terceira": resp,
                         "notas_terceira": f["notas"].str.strip()})


def maioria(respostas):
    v, n = Counter(respostas).most_common(1)[0]
    return v if n >= 2 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_filtro"))
    args = ap.parse_args()

    chave = pd.read_csv(args.recolha / "terceira_opiniao_chave.csv")
    entregues = [n for n in ANOTADORES if (args.recolha / f"terceira_opiniao_{n}_feito.csv").exists()]
    print(f"Entregues: {entregues}; em falta: {[n for n in ANOTADORES if n not in entregues]}")
    if not entregues:
        raise SystemExit("nenhum ficheiro terceira_opiniao_<nome>_feito.csv em " + str(args.recolha))
    avisos = []
    ter = pd.concat([ler(args.recolha, n, avisos) for n in entregues], ignore_index=True)
    if avisos:
        print("Normalizações aplicadas (ficheiros intactos):\n  " + "\n  ".join(avisos))
    esperado = len(chave[chave["terceiro_anotador"].isin(entregues)])
    d = chave.merge(ter, on=["id", "terceiro_anotador"])
    if len(d) != len(ter) or len(d) != esperado:
        raise SystemExit(f"{len(ter)} respostas, {len(d)} reconhecidas, {esperado} esperadas: faltam ou sobram notícias")

    s = pd.read_csv(args.pasta / "segunda_opiniao_resultado.csv", keep_default_na=False)
    d = d.merge(s[["id", "primeira", "segunda", "filtro", "titulo"]], on="id")
    d["final_ambito"] = [maioria([x[0] for x in (a, b, c)]) for a, b, c in zip(d["primeira"], d["segunda"], d["terceira"])]
    d["final"] = [maioria([a, b, c]) for a, b, c in zip(d["primeira"], d["segunda"], d["terceira"])]
    desempate = args.recolha / "desempate_terceira.csv"
    if desempate.exists():
        manual = pd.read_csv(desempate, dtype=str, keep_default_na=False).set_index("id")["resposta"]
        d["final"] = [x or manual.get(str(i), "") for x, i in zip(d["final"], d["id"])]
    d["regra"] = ["maioria" if x else "sem maioria: decide o grupo" for x in d["final"]]
    d.loc[(d["regra"] == "maioria") & ~d.apply(lambda r: r["final"] in (r["primeira"], r["segunda"], r["terceira"]), axis=1), "regra"] = "desempate do grupo"
    d.drop(columns="titulo").assign(titulo=d["titulo"].str[:90]).to_csv(args.pasta / "opiniao_final.csv", index=False)

    print(f"\n{len(d)} notícias com três opiniões")
    print("Terceira concorda com a primeira:", int((d["terceira"] == d["primeira"]).sum()),
          "| com a segunda:", int((d["terceira"] == d["segunda"]).sum()),
          "| com nenhuma:", int(((d["terceira"] != d["primeira"]) & (d["terceira"] != d["segunda"])).sum()))
    print("\nResposta final por subgrupo (âmbito):")
    print(d.groupby("subgrupo")["final_ambito"].value_counts().unstack(fill_value=0).to_string())
    sem = d[d["final"] == ""]
    if len(sem):
        print(f"\n{len(sem)} sem maioria na resposta completa (escrever data/recolha/desempate_terceira.csv com id,resposta):")
        print(sem[["id", "subgrupo", "primeira", "segunda", "terceira", "titulo"]].assign(titulo=sem["titulo"].str[:60]).to_string(index=False))


if __name__ == "__main__":
    main()
