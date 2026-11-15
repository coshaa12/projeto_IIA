"""Avaliação do pré-filtro e do filtro com as respostas finais (D029/D034): primeira, segunda e terceira opinião.

Não altera data/avaliacao_filtro/ (valores de primeira opinião, src/avaliar_filtro.py). Reutiliza as funções desse
script e aplica, por cima de verdade.csv, a resposta final das notícias revistas:
  - as 85 com segunda opinião (D029): se a segunda concorda com a primeira, fica igual;
  - as 28 em que discordavam: maioria das três opiniões (data/avaliacao_filtro/opiniao_final.csv, src/resolver_opinioes).
As restantes ficam com a primeira opinião (ou com a decisão das 4 respostas, nas comuns).

Cenários (D034):
  primeira      só a primeira opinião (igual a avaliacao.json)
  final         respostas finais nas notícias revistas, primeira opinião nas outras
  extrapolado   como "final", mais, nas "certas" do C não revistas e de um só anotador, a taxa de inversão observada nas
                33 "certas" revistas (valor esperado; sem IC próprio)

Saídas em data/avaliacao_filtro_final/: resultado.json, resultado.md, por_jornal.csv e os CSV de avaliar_a/b/c.

Uso:
    python -m src.avaliar_filtro_final
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import pandas as pd

from src.avaliar_filtro import JORNAIS, avaliar_a, avaliar_b, avaliar_c, carregar, extrapolar, prop


def resposta(ambito, tipo):
    return "n" if ambito == "n" else f"s:{tipo}"


def aplicar_final(v, final):
    v = v.copy()
    f = final.set_index("id")
    for col_amb, col_tipo in [("real_ambito", "real_tipo")]:
        for i in f.index:
            m = v["id"] == i
            if not m.any():
                raise SystemExit(f"id {i} de opiniao_final.csv não está em verdade.csv")
            r = f.loc[i, "final"]
            if not r:
                raise SystemExit(f"id {i} sem resposta final (falta desempate)")
            v.loc[m, col_amb] = "n" if r == "n" else "s"
            v.loc[m, col_tipo] = "" if r == "n" else r.split(":", 1)[1]
    return v


def medir(v, args, split, n_class, n_sem_tipo, n_rej, saida, corpus):
    res = {}
    with contextlib.redirect_stdout(io.StringIO()):
        c = avaliar_c(v, corpus, split, saida, res)
        b = avaliar_b(v, corpus, saida, res, n_sem_tipo)
        a = avaliar_a(v, args.recolha, saida, res, n_rej)
        ext = extrapolar(c, b, a, n_class, n_sem_tipo, n_rej, res, verbose=False)  # verbose=False: não grava ficheiros
    res["extrapolacao"] = ext
    pc = c.groupby("fonte")["no_ambito"].agg(["sum", "count"])
    pb = b.groupby("fonte")["no_ambito"].agg(["sum", "count"])
    pa = a.groupby("fonte")["no_ambito"].agg(["sum", "count"])
    linhas = []
    for j in JORNAIS:
        ach = n_class[j] * pc.loc[j, "sum"] / pc.loc[j, "count"]
        pbj = n_sem_tipo[j] * pb.loc[j, "sum"] / pb.loc[j, "count"]
        paj = n_rej[j] * pa.loc[j, "sum"] / pa.loc[j, "count"]
        linhas.append({"fonte": j, "A_no_ambito": f"{int(pa.loc[j, 'sum'])}/{int(pa.loc[j, 'count'])}",
                       "achadas": round(ach), "perdidas_B": round(pbj), "perdidas_A": round(paj),
                       "revocacao_total": round(ach / (ach + pbj + paj), 3)})
    return res, pd.DataFrame(linhas), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_filtro"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--saida", type=Path, default=Path("data/avaliacao_filtro_final"))
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    v, _, corpus = carregar(args)
    split = pd.read_csv(args.split, keep_default_na=False, usecols=["fonte", "para_classificacao", "a"])
    split["para_classificacao"] = split["para_classificacao"].astype(str) == "True"
    cand = pd.read_csv(args.recolha / "candidatos.csv", usecols=["fonte", "exclusao", "pre_filtro"])
    n_rej = cand[cand["exclusao"].isna() & ~cand["pre_filtro"]]["fonte"].value_counts().to_dict()
    todo = pd.read_csv(args.recolha / "corpus.csv", usecols=["fonte", "exclusao", "para_classificacao"], keep_default_na=False)
    n_sem_tipo = todo[todo["exclusao"] == "sem_tipo"]["fonte"].value_counts().to_dict()
    n_class = todo[todo["para_classificacao"].astype(str) == "True"]["fonte"].value_counts().to_dict()

    seg = pd.read_csv(args.pasta / "segunda_opiniao_resultado.csv", keep_default_na=False)
    fin = pd.read_csv(args.pasta / "opiniao_final.csv", keep_default_na=False)
    v_ids = v.set_index("id")
    prim = {i: resposta(v_ids.loc[i, "real_ambito"], v_ids.loc[i, "real_tipo"]) for i in seg["id"]}
    if any(prim[i] != p for i, p in zip(seg["id"], seg["primeira"])):
        raise SystemExit("a primeira opinião de segunda_opiniao_resultado.csv não coincide com verdade.csv")
    discord = set(seg.loc[seg["primeira"] != seg["segunda"], "id"])
    if discord != set(fin["id"]):
        raise SystemExit(f"as discordâncias ({len(discord)}) não coincidem com opiniao_final.csv ({len(fin)})")

    cen = {}
    tabelas = {}
    for nome, vv in [("primeira", v), ("final", aplicar_final(v, fin))]:
        sub = args.saida / nome
        sub.mkdir(exist_ok=True)
        cen[nome], tabelas[nome], c = medir(vv, args, split, n_class, n_sem_tipo, n_rej, sub, corpus)
        tabelas[nome].to_csv(sub / "por_jornal.csv", index=False)
        if nome == "final":
            c_final = c

    # extrapolado: taxa de inversão nas "certas" do C revistas, aplicada às certas não revistas de um só anotador
    certas_rev = seg[seg["subgrupo"] == "C_certas"]["id"]
    fin_c = aplicar_final(v, fin).set_index("id")
    inv_amb = sum(fin_c.loc[i, "real_ambito"] == "n" for i in certas_rev)
    inv_tipo = sum(fin_c.loc[i, "real_ambito"] == "n" or fin_c.loc[i, "real_tipo"] != fin_c.loc[i, "filtro_tipo"] for i in certas_rev)
    c0 = v[v["grupo"] == "C_corpus_classificacao"]
    certas0 = c0[(c0["real_ambito"] == "s") & (c0["real_tipo"] == c0["filtro_tipo"])]
    nao_rev = certas0[~certas0["id"].isin(seg["id"]) & (certas0["origem"] == "anotador_unico")]
    n = len(c_final)
    k_amb = int(c_final["no_ambito"].sum()) - inv_amb / len(certas_rev) * len(nao_rev)
    k_tipo = int(c_final["tipo_certo"].sum()) - inv_tipo / len(certas_rev) * len(nao_rev)
    n_amb_ext = k_amb  # notícias no âmbito (esperado)
    cen["extrapolado"] = {
        "certas_revistas": len(certas_rev), "inversoes_ambito": int(inv_amb), "inversoes_tipo": int(inv_tipo),
        "certas_nao_revistas_um_anotador": len(nao_rev),
        "C_precisao_ambito": round(k_amb / n, 3), "C_acerto_tipo_total": round(k_tipo / n, 3),
        "C_acerto_tipo_dado_ambito": round(k_tipo / n_amb_ext, 3),
        "nota": "valor esperado; o IC do cenário 'final' serve de referência, mas é estreito demais"}

    (args.saida / "resultado.json").write_text(json.dumps(cen, indent=2, ensure_ascii=False, default=str))
    f = lambda d: f"{d['k']}/{d['n']} = {d['p']:.3f} ({d['ic95_lo']:.3f}-{d['ic95_hi']:.3f})"
    md = ["# Pré-filtro e filtro com as respostas finais (D029/D034)", "",
          "| medida | primeira opinião | final (revistas) | extrapolado |", "|---|---|---|---|"]
    for chave, nome in [("A_no_ambito", "A: rejeitadas do pré-filtro no âmbito"), ("B_no_ambito", "B: 'sem_tipo' no âmbito"),
                        ("C_precisao_ambito", "C: precisão do âmbito"), ("C_acerto_tipo_dado_ambito", "C: tipo certo, dado o âmbito"),
                        ("C_acerto_tipo_total", "C: tipo certo (n conta como erro)")]:
        e = cen["extrapolado"].get(chave, "")
        md.append(f"| {nome} | {f(cen['primeira'][chave])} | {f(cen['final'][chave])} | {e} |")
    for chave, nome in [("revocacao_filtro", "revocação do filtro (só B)"), ("revocacao_total", "revocação conjunta (A e B)")]:
        p, q = cen["primeira"]["extrapolacao"][chave], cen["final"]["extrapolacao"][chave]
        md.append(f"| {nome} | {p[0]:.3f} ({p[1]:.3f}-{p[2]:.3f}) | {q[0]:.3f} ({q[1]:.3f}-{q[2]:.3f}) | |")
    md += ["", f"Extrapolado: {cen['extrapolado']['inversoes_ambito']} inversões de âmbito e {cen['extrapolado']['inversoes_tipo']} de tipo "
           f"nas {cen['extrapolado']['certas_revistas']} 'certas' revistas, aplicadas às {cen['extrapolado']['certas_nao_revistas_um_anotador']} "
           "não revistas de um só anotador (valor esperado).", "", "Por jornal, cenário final:", "", "```\n" + tabelas["final"].to_string(index=False) + "\n```",
           "", "Por jornal, primeira opinião:", "", "```\n" + tabelas["primeira"].to_string(index=False) + "\n```"]
    (args.saida / "resultado.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
