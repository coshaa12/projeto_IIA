"""Verdade-terreno da revisão manual (D027) e concordância entre anotadores.

Junta os quatro ficheiros anotados (data/recolha/revisao_<nome>_feito.csv) com a chave
(data/recolha/revisao.csv: grupo e rótulo do filtro) e produz, em data/avaliacao_filtro/:

  verdade.csv         uma linha por notícia, com a resposta real (às cegas, sem ver o filtro) e o rótulo do filtro
  respostas.csv       uma linha por (notícia, anotador), com a resposta final e a original
  concordancia.json   kappa de Fleiss e de Cohen nas 40 notícias comuns, medido sobre as respostas ORIGINAIS
  discordancias.csv   as notícias comuns em que os quatro não responderam o mesmo

Regras:
  - Notícia anotada por uma só pessoa: vale essa resposta.
  - Notícia comum (anotada pelos quatro): vale a maioria (>= 3 em 4). Sem maioria (2-2, ...), decide o grupo
    e o resultado vai para data/recolha/desempate.csv (id, real_ambito, real_tipo, motivo). Enquanto não
    houver decisão, a notícia fica com origem "sem_decisao" e não entra nas medições.
  - Se alguém mudou uma resposta depois de ver as discordâncias (data/recolha/alteracoes_posteriores.csv),
    o ficheiro _feito tem a resposta final e o kappa usa a original (senão a concordância ficava inflacionada).
  - Resposta = "n" ou "s:<tipo>" (tipo: autarquicas, legislativas, presidenciais, europeias, regionais).

Uso:
    python -m src.verdade
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ANOTADORES = ["david", "diogo", "goncalo", "joao"]
TIPOS = {"autarquicas", "legislativas", "presidenciais", "europeias", "regionais"}
COL_AMBITO = "no_ambito_real(s/n)"
COL_TIPO = "tipo_real"
MAIORIA = 3  # em 4 anotadores


def ler_respostas(recolha, chave):
    """Tabela longa (id, anotador, resposta, notas) a partir dos quatro ficheiros _feito, já validada."""
    partes = []
    for nome in ANOTADORES:
        f = pd.read_csv(recolha / f"revisao_{nome}_feito.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        a, t = f[COL_AMBITO].str.strip(), f[COL_TIPO].str.strip()
        invalidas = ~a.isin(["s", "n"]) | ((a == "s") & ~t.isin(TIPOS)) | ((a == "n") & (t != ""))
        if invalidas.any():
            raise SystemExit(f"{nome}: respostas inválidas nos ids {list(f.loc[invalidas, 'id'])}")
        ids = f["id"].astype(int)
        if ids.duplicated().any():
            raise SystemExit(f"{nome}: ids repetidos")
        esperado = set(chave.loc[chave["anotador"].isin([nome, "todos"]), "id"])
        if set(ids) != esperado:
            raise SystemExit(f"{nome}: os ids não coincidem com os que lhe foram atribuídos")
        partes.append(pd.DataFrame({"id": ids, "anotador": nome,
                                    "resposta": np.where(a == "n", "n", "s:" + t),
                                    "notas": f["notas"].str.strip()}))
    return pd.concat(partes, ignore_index=True)


def aplicar_originais(respostas, recolha):
    """Acrescenta resposta_original (antes de alterações posteriores, ver alteracoes_posteriores.csv)."""
    respostas = respostas.assign(resposta_original=respostas["resposta"])
    f = recolha / "alteracoes_posteriores.csv"
    if f.exists():
        for r in pd.read_csv(f, dtype=str).itertuples():
            m = (respostas["id"] == int(r.id)) & (respostas["anotador"] == r.anotador)
            if respostas.loc[m, "resposta"].iloc[0] != r.resposta_final:
                raise SystemExit(f"alteracoes_posteriores.csv: {r.anotador} id {r.id} não tem a resposta final indicada")
            respostas.loc[m, "resposta_original"] = r.resposta_original
    return respostas


def cohen(x, y):
    x, y = np.array(x), np.array(y)
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in set(x) | set(y))
    return (po - pe) / (1 - pe)


def fleiss(matriz):
    """matriz: itens × avaliadores (rótulos)."""
    m = np.array(matriz)
    n = m.shape[1]
    cats = sorted(set(m.ravel()))
    cont = np.array([[(linha == c).sum() for c in cats] for linha in m])
    p_i = ((cont ** 2).sum(1) - n) / (n * (n - 1))
    p_j = cont.sum(0) / cont.sum()
    return (p_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())


def concordancia(comuns, chave):
    """Concordância nas notícias comuns, com as respostas originais. comuns: id × anotador -> resposta_original."""
    def ambito(s):
        return s.map(lambda r: r[0])
    res = {"n_comuns": int(len(comuns)), "pares": {}, "taxa_s": {}}
    for nome, rotulo in [("ambito", ambito), ("ambito_tipo", lambda s: s)]:
        t = comuns.apply(rotulo)
        res[f"fleiss_{nome}"] = round(float(fleiss(t.values)), 3)
        res[f"unanimes_{nome}"] = int((t.nunique(axis=1) == 1).sum())
        for a, b in itertools.combinations(ANOTADORES, 2):
            par = res["pares"].setdefault(f"{a}-{b}", {})
            par[f"acordo_{nome}"] = round(float((t[a] == t[b]).mean()), 3)
            par[f"cohen_{nome}"] = round(float(cohen(t[a], t[b])), 3)
    for nome in ANOTADORES:
        res["taxa_s"][nome] = round(float((comuns[nome] != "n").mean()), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--saida", type=Path, default=Path("data/avaliacao_filtro"))
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    chave = pd.read_csv(args.recolha / "revisao.csv", dtype={"id": int}, keep_default_na=False)
    respostas = aplicar_originais(ler_respostas(args.recolha, chave), args.recolha)
    respostas.to_csv(args.saida / "respostas.csv", index=False)

    # concordância (respostas originais) nas comuns
    ids_comuns = chave.loc[chave["anotador"] == "todos", "id"].tolist()
    comuns = (respostas[respostas["id"].isin(ids_comuns)]
              .pivot(index="id", columns="anotador", values="resposta_original")[ANOTADORES])
    conc = concordancia(comuns, chave)
    (args.saida / "concordancia.json").write_text(json.dumps(conc, indent=2, ensure_ascii=False))

    # verdade-terreno
    desempate = {}
    f = args.recolha / "desempate.csv"
    if f.exists():
        desempate = {int(r.id): r for r in pd.read_csv(f, dtype=str, keep_default_na=False).itertuples()}
    linhas = []
    for r in chave.itertuples():
        resp = respostas[respostas["id"] == r.id]
        contagem = Counter(resp["resposta"])
        melhor, n_melhor = contagem.most_common(1)[0]
        if len(resp) == 1:
            final, origem = melhor, "anotador_unico"
        elif n_melhor >= MAIORIA:
            final, origem = melhor, "unanime" if n_melhor == len(resp) else "maioria"
        elif r.id in desempate:
            d = desempate[r.id]
            final, origem = ("n" if d.real_ambito == "n" else f"s:{d.real_tipo}"), "desempate"
        else:
            final, origem = None, "sem_decisao"
        linhas.append({
            "id": r.id, "grupo": r.grupo, "fonte": r.fonte, "data_pub": r.data_pub, "titulo": r.titulo,
            "url": r.url, "link_arquivo": r.link_arquivo, "filtro_tipo": r.tipo, "filtro_exclusao": r.exclusao,
            "anotador": r.anotador, "n_respostas": len(resp), "origem": origem,
            "real_ambito": None if final is None else final[0],
            "real_tipo": None if final is None or final == "n" else final.split(":")[1],
            "respostas": " | ".join(f"{a}={x}" for a, x in zip(resp["anotador"], resp["resposta"])),
            "notas": " | ".join(f"{a}: {x}" for a, x in zip(resp["anotador"], resp["notas"]) if x),
        })
    verdade = pd.DataFrame(linhas)
    verdade.to_csv(args.saida / "verdade.csv", index=False)

    # discordâncias entre os originais das comuns
    orig = comuns.copy()
    disc = orig[orig.nunique(axis=1) > 1].join(verdade.set_index("id")[["grupo", "fonte", "titulo", "link_arquivo",
                                                                      "filtro_tipo", "origem", "real_ambito",
                                                                      "real_tipo"]])
    disc.to_csv(args.saida / "discordancias.csv")

    print(f"Respostas: {len(respostas)} ({respostas['anotador'].value_counts().to_dict()}); notícias: {len(verdade)}")
    print(f"Origem da resposta final: {verdade['origem'].value_counts().to_dict()}")
    print(f"Comuns ({conc['n_comuns']}): Fleiss âmbito {conc['fleiss_ambito']}, âmbito+tipo {conc['fleiss_ambito_tipo']}; "
          f"unânimes {conc['unanimes_ambito_tipo']}/{conc['n_comuns']}")
    for par, v in conc["pares"].items():
        print(f"  {par:16} âmbito: acordo {v['acordo_ambito']:.3f} kappa {v['cohen_ambito']:.3f} | "
              f"âmbito+tipo: acordo {v['acordo_ambito_tipo']:.3f} kappa {v['cohen_ambito_tipo']:.3f}")
    sem = verdade[verdade["origem"] == "sem_decisao"]
    if len(sem):
        print(f"POR DECIDIR (acrescentar a data/recolha/desempate.csv): ids {sem['id'].tolist()}")
    print(f"Discordâncias nas comuns (originais): ids {disc.index.tolist()}")


if __name__ == "__main__":
    main()
