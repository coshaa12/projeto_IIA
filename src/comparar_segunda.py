"""Compara a segunda opinião (D029) com a primeira e com o filtro.

Lê data/recolha/segunda_opiniao_<nome>_feito.csv dos anotadores que já entregaram (os que faltam são
indicados) e a chave segunda_opiniao_chave.csv. Respostas do tipo escritas com gralhas ou acentos são
normalizadas (sem acentos, minúsculas, e o tipo válido mais parecido com cutoff 0,8); cada normalização
é impressa, para o grupo confirmar. Os ficheiros não são alterados.

Saída em data/avaliacao_filtro/: segunda_opiniao_resultado.csv (uma linha por notícia entregue).

Uso:
    python -m src.comparar_segunda
"""

import argparse
import difflib
import unicodedata
from pathlib import Path

import pandas as pd

from src.verdade import ANOTADORES, COL_AMBITO, COL_TIPO, TIPOS


def sem_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalizar_tipo(t, avisos, nome, id_):
    limpo = sem_acentos(t.strip().lower())
    if limpo in TIPOS or limpo == "":
        if limpo != t:
            avisos.append(f"{nome} id {id_}: '{t}' -> '{limpo}'")
        return limpo
    perto = difflib.get_close_matches(limpo, sorted(TIPOS), n=1, cutoff=0.8)
    if not perto:
        raise SystemExit(f"{nome} id {id_}: tipo '{t}' não reconhecido")
    avisos.append(f"{nome} id {id_}: '{t}' -> '{perto[0]}'")
    return perto[0]


def ler(recolha, nome, avisos):
    f = pd.read_csv(recolha / f"segunda_opiniao_{nome}_feito.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    a = f[COL_AMBITO].str.strip().str.lower()
    if not a.isin(["s", "n"]).all():
        raise SystemExit(f"{nome}: há respostas s/n inválidas ou em branco")
    tipos = [normalizar_tipo(t, avisos, nome, i) for t, i in zip(f[COL_TIPO], f["id"])]
    resp = ["n" if x == "n" else f"s:{t}" for x, t in zip(a, tipos)]
    if any(x.endswith(":") for x in resp) or any(x == "n" and t for x, t in zip(a, tipos)):
        raise SystemExit(f"{nome}: há 's' sem tipo ou 'n' com tipo")
    return pd.DataFrame({"id": f["id"].astype(int), "segundo_anotador": nome, "segunda": resp,
                         "notas_segunda": f["notas"].str.strip()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_filtro"))
    args = ap.parse_args()

    chave = pd.read_csv(args.recolha / "segunda_opiniao_chave.csv")
    entregues = [n for n in ANOTADORES if (args.recolha / f"segunda_opiniao_{n}_feito.csv").exists()]
    print(f"Entregues: {entregues}; em falta: {[n for n in ANOTADORES if n not in entregues]}")
    avisos = []
    seg = pd.concat([ler(args.recolha, n, avisos) for n in entregues], ignore_index=True)
    if avisos:
        print("Normalizações aplicadas (ficheiros intactos):\n  " + "\n  ".join(avisos))
    d = chave.merge(seg, on=["id", "segundo_anotador"])
    if len(d) != len(seg):
        raise SystemExit("há notícias entregues que não estavam atribuídas a esse anotador")

    resp = pd.read_csv(args.pasta / "respostas.csv", keep_default_na=False)
    verdade = pd.read_csv(args.pasta / "verdade.csv", keep_default_na=False)
    d = d.merge(resp[["id", "anotador", "resposta", "notas"]].rename(columns={"anotador": "anotador_original",
                                                                          "resposta": "primeira", "notas": "notas_primeira"}),
                on=["id", "anotador_original"])
    d = d.merge(verdade[["id", "grupo", "fonte", "titulo", "filtro_tipo", "link_arquivo"]], on="id")
    d["filtro"] = d["filtro_tipo"].map(lambda t: f"s:{t}" if t else "")
    d["concordam_ambito"] = d["primeira"].str[0] == d["segunda"].str[0]
    d["concordam"] = d["primeira"] == d["segunda"]
    d["segunda_concorda_filtro"] = d["segunda"] == d["filtro"]
    d["segunda_ambito_s"] = d["segunda"] != "n"
    d.to_csv(args.pasta / "segunda_opiniao_resultado.csv", index=False)

    print(f"\n{len(d)} notícias com segunda opinião ({len(chave)} atribuídas)\n")
    t = d.groupby("subgrupo").agg(n=("id", "size"), concordam_ambito=("concordam_ambito", "sum"), concordam=("concordam", "sum"))
    t["taxa_ambito"] = (t["concordam_ambito"] / t["n"]).round(2)
    t["taxa_ambito_tipo"] = (t["concordam"] / t["n"]).round(2)
    print("Concordância da segunda com a primeira, por subgrupo:\n" + t.to_string())
    a = d[d["subgrupo"] == "A_positivas"]
    print(f"\nA positivas: a segunda opinião confirma 's' em {a['segunda_ambito_s'].sum()}/{len(a)}")
    for sub in ["C_erros", "C_certas"]:
        c = d[d["subgrupo"] == sub]
        if len(c):
            print(f"{sub}: a segunda opinião concorda com o filtro em {c['segunda_concorda_filtro'].sum()}/{len(c)}")
    print("\nPor par (original -> segunda): concordância no âmbito")
    print(d.groupby(["anotador_original", "segundo_anotador"])["concordam_ambito"].agg(["sum", "count"]).to_string())
    disc = d[~d["concordam"]]
    print(f"\nDiscordâncias (precisam de terceira opinião ou discussão): {len(disc)}")
    print(disc[["id", "subgrupo", "anotador_original", "primeira", "segundo_anotador", "segunda", "filtro", "titulo"]]
          .assign(titulo=disc["titulo"].str[:60]).to_string(index=False))


if __name__ == "__main__":
    main()
