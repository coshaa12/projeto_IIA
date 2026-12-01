"""Avaliação do pré-filtro e do filtro com a revisão manual (D027): quanto acertam e porquê.

Parte de data/avaliacao_filtro/verdade.csv e respostas.csv (python -m src.verdade). Não altera nenhum dado.

  C  precisão do âmbito e do tipo (notícias que o filtro classificou), por jornal, tipo e anotador;
     matriz de confusão; taxa de erro segundo o sinal eleitoral, o tipo no título, a ambiguidade e a
     distância à eleição; lista dos erros para ler (erros_C.csv).
  B  revocação do filtro: das "sem_tipo", quantas eram afinal eleições portuguesas (perdas_B.csv).
  A  revocação do pré-filtro: das rejeitadas, quantas eram eleições; e se o filtro as teria aceitado
     (perdas_A.csv). Separa a perda do pré-filtro da perda do filtro.
  Extrapolação para o universo (estimativa com intervalo por bootstrap dentro de cada jornal).
  Efeito do anotador: taxa de "s" por anotador e grupo, testes, e a precisão do filtro sem cada anotador.

Saídas em data/avaliacao_filtro/ (CSV) e avaliacao.json (números-chave). Tudo reprodutível (semente 42).

Uso:
    python -m src.avaliar_filtro
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from src.filtro import TIPOS, classificar
from src.pesquisa import sem_acentos
from src.split import ELEICOES

SEMENTE = 42
N_BOOT = 5000
JORNAIS = ["dn", "expresso", "jn", "observador", "publico", "rtp"]
Z = 1.96

# pistas (provisórias, só para organizar a leitura dos erros; a categorização final é manual)
PISTAS = {
    "governo/posse": r"tomada de posse|toma posse|tomam posse|empossa|formacao do governo|programa do governo|"
                     r"orcamento|ministr|secretari[oa] de estado|governo",
    "vida partidaria": r"congresso|diretas|conselho nacional|comissao politica|mocao|lider do (psd|ps|cds|bloco|pcp)|"
                       r"candidatura a lider|sucessao d",
    "outras eleicoes": r"bastonario|ordem dos|benfica|sporting|fc porto|clube|reitor|sindicat|referendo|"
                       r"assembleia.geral",
    "justica": r"tribunal|julgamento|arguido|acusa|detido|condenad|ministerio publico|processo",
}


def wilson(k, n, z=Z):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def prop(k, n):
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "p": round(k / n, 3) if n else np.nan, "ic95_lo": round(lo, 3), "ic95_hi": round(hi, 3)}


def tabela_prop(df, por, acerto):
    """Proporção de `acerto` (booleano) por grupo de `por`, com IC de Wilson."""
    linhas = []
    for chave, g in df.groupby(por, observed=True):
        linhas.append({"grupo": chave, **prop(int(g[acerto].sum()), len(g))})
    return pd.DataFrame(linhas)


def distancia_eleicao(data, tipo):
    """Dias até à eleição mais próxima desse tipo (None se não houver data ou tipo)."""
    if not isinstance(data, str) or tipo not in ELEICOES:
        return np.nan
    d = pd.Timestamp(data)
    return min(abs((d - pd.Timestamp(e)).days) for e in ELEICOES[tipo])


def pista(texto):
    t = sem_acentos(texto)
    for nome, p in PISTAS.items():
        if re.search(p, t):
            return nome
    return "sem_pista"


def carregar(args):
    verdade = pd.read_csv(args.pasta / "verdade.csv", keep_default_na=False)
    respostas = pd.read_csv(args.pasta / "respostas.csv", keep_default_na=False)
    chave = pd.read_csv(args.recolha / "revisao.csv", keep_default_na=False, usecols=["id", "inicio_texto"])
    verdade = verdade.merge(chave, on="id", how="left")
    corpus = pd.read_csv(args.recolha / "corpus.csv", keep_default_na=False,
                         usecols=["url", "seccao_meta", "tipo_seccao", "ambiguo", "n_regionais", "n_legislativas",
                                  "n_presidenciais", "n_autarquicas", "n_europeias"])
    corpus["ambiguo"] = corpus["ambiguo"].astype(str) == "True"
    sem_decisao = verdade[verdade["origem"] == "sem_decisao"]["id"].tolist()
    if sem_decisao:
        print(f"AVISO: ids sem decisão (ficam de fora das medições): {sem_decisao}\n")
    return verdade[verdade["origem"] != "sem_decisao"].copy(), respostas, corpus


def sinais(df):
    """Contagem de sinais eleitorais do tipo atribuído pelo filtro e do real, e o máximo."""
    n = df[[f"n_{t}" for t in TIPOS]].astype(float)
    n.columns = list(TIPOS)
    df["sinal_max"] = n.max(axis=1)
    df["sinal_filtro"] = [n.loc[i, t] if t in n.columns else np.nan for i, t in zip(df.index, df["filtro_tipo"])]
    df["sinal_real"] = [n.loc[i, t] if isinstance(t, str) and t in n.columns else np.nan
                        for i, t in zip(df.index, df["real_tipo"])]
    return df


def avaliar_c(v, corpus, split, saida, res):
    c = v[v["grupo"] == "C_corpus_classificacao"].merge(corpus, on="url", how="left")
    c = sinais(c.reset_index(drop=True))
    c["no_ambito"] = c["real_ambito"] == "s"
    c["tipo_certo"] = c["no_ambito"] & (c["real_tipo"] == c["filtro_tipo"])
    c["erro"] = ~c["tipo_certo"]
    print("=" * 78 + "\nC  PRECISÃO (notícias que o filtro classificou)\n" + "=" * 78)

    # pesos: peso do jornal no universo de onde saiu o C (dev de A, para classificação)
    dev = split[split["para_classificacao"] & (split["a"] == "dev")]
    peso = dev["fonte"].value_counts(normalize=True)
    por_j = c.groupby("fonte").agg(n=("id", "size"), ambito=("no_ambito", "mean"), tipo=("tipo_certo", "mean"))
    res["C_precisao_ambito"] = prop(c["no_ambito"].sum(), len(c))
    res["C_precisao_ambito_ponderada"] = round(float((por_j["ambito"] * peso[por_j.index]).sum()), 3)
    res["C_acerto_tipo_total"] = prop(c["tipo_certo"].sum(), len(c))
    res["C_acerto_tipo_total_ponderado"] = round(float((por_j["tipo"] * peso[por_j.index]).sum()), 3)
    com_tipo = c[c["no_ambito"]]
    res["C_acerto_tipo_dado_ambito"] = prop(com_tipo["tipo_certo"].sum(), len(com_tipo))
    print(f"Âmbito certo: {res['C_precisao_ambito']}  (ponderado pelo peso dos jornais: {res['C_precisao_ambito_ponderada']})")
    print(f"Tipo certo (entre as que estão no âmbito): {res['C_acerto_tipo_dado_ambito']}")
    print(f"Tipo certo (em todas, 'n' conta como erro): {res['C_acerto_tipo_total']} "
          f"(ponderado: {res['C_acerto_tipo_total_ponderado']})")

    for nome, por, acerto in [("jornal", "fonte", "no_ambito"), ("tipo do filtro", "filtro_tipo", "no_ambito")]:
        t = tabela_prop(c, por, acerto)
        t.to_csv(saida / f"C_ambito_por_{por}.csv", index=False)
        print(f"\nPrecisão do âmbito por {nome}:\n{t.to_string(index=False)}")
    t = tabela_prop(com_tipo, "filtro_tipo", "tipo_certo")
    t.to_csv(saida / "C_tipo_por_filtro_tipo.csv", index=False)
    print(f"\nTipo certo (dentro do âmbito) por tipo do filtro:\n{t.to_string(index=False)}")

    conf = pd.crosstab(c["filtro_tipo"], c["real_ambito"].where(c["real_ambito"] == "n", c["real_tipo"]).fillna("n"))
    conf.to_csv(saida / "C_confusao.csv")
    print(f"\nMatriz de confusão (linhas: filtro; colunas: real):\n{conf.to_string()}")

    # porquê: taxa de erro segundo propriedades da notícia
    c["sinal_classe"] = pd.cut(c["sinal_filtro"], [-1, 2, 5, 10, 1e9], labels=["0-2", "3-5", "6-10", ">10"])
    c["tipo_no_titulo"] = [bool(TIPOS[t].search(sem_acentos(x))) for t, x in zip(c["filtro_tipo"], c["titulo"])]
    c["dias_eleicao"] = [distancia_eleicao(d, t) for d, t in zip(c["data_pub"], c["filtro_tipo"])]
    c["distancia"] = pd.cut(c["dias_eleicao"], [-1, 30, 90, 365, 1e9], labels=["<=30 dias", "31-90", "91-365", ">365"])
    c["seccao_concorda"] = np.where(c["tipo_seccao"].isin(list(TIPOS)), c["tipo_seccao"] == c["filtro_tipo"], None)
    c["seccao_concorda"] = c["seccao_concorda"].map({True: "secção concorda", False: "secção discorda", None: "sem secção própria"})
    c["ambiguo"] = c["ambiguo"].map({True: "ambígua (2 tipos)", False: "não ambígua"})
    print("\nPORQUÊ: taxa de erro (âmbito ou tipo errado) segundo propriedades da notícia")
    porque = []
    for col, nome in [("sinal_classe", "sinais do tipo do filtro no texto (título pesa 3)"),
                      ("tipo_no_titulo", "título menciona o tipo atribuído"),
                      ("distancia", "distância à eleição mais próxima desse tipo"),
                      ("seccao_concorda", "secção do jornal"), ("ambiguo", "ambiguidade entre tipos")]:
        t = tabela_prop(c, col, "erro")
        t.insert(0, "propriedade", nome)
        porque.append(t)
        print(f"\n  {nome}:\n" + "\n".join(
            f"    {r.grupo!s:22} erro {r.k:3d}/{r.n:3d} = {r.p:.2f}  IC95 [{r.ic95_lo:.2f}, {r.ic95_hi:.2f}]"
            for r in t.itertuples()))
    pd.concat(porque).to_csv(saida / "C_porque.csv", index=False)

    # erros para ler
    c["pista_tipo_n"] = [pista(f"{t} {x}") if a == "n" else "" for t, x, a in zip(c["titulo"], c["inicio_texto"], c["real_ambito"])]
    erros = c[c["erro"]].copy()
    erros["tipo_de_erro"] = np.where(erros["real_ambito"] == "n", "fora do âmbito", "tipo trocado")
    erros[["id", "fonte", "data_pub", "titulo", "tipo_de_erro", "filtro_tipo", "real_tipo", "sinal_filtro", "sinal_real",
           "ambiguo", "dias_eleicao", "pista_tipo_n", "respostas", "notas", "link_arquivo"]].to_csv(saida / "erros_C.csv", index=False)
    print(f"\nErros: {len(erros)} em {len(c)} ({erros['tipo_de_erro'].value_counts().to_dict()}); lista em erros_C.csv")
    print(f"Pistas (provisórias) nos fora de âmbito: {erros[erros['tipo_de_erro'] == 'fora do âmbito']['pista_tipo_n'].value_counts().to_dict()}")
    print("Trocas de tipo (filtro -> real):",
          erros[erros["tipo_de_erro"] == "tipo trocado"].groupby(["filtro_tipo", "real_tipo"]).size().to_dict())
    return c


def avaliar_b(v, corpus, saida, res, n_sem_tipo):
    b = v[v["grupo"] == "B_sem_tipo"].copy()
    b["no_ambito"] = b["real_ambito"] == "s"
    print("\n" + "=" * 78 + "\nB  REVOCAÇÃO DO FILTRO (notícias 'sem_tipo')\n" + "=" * 78)
    t = tabela_prop(b, "fonte", "no_ambito")
    t["universo"] = t["grupo"].map(n_sem_tipo)
    t["perdidas_estimadas"] = (t["p"] * t["universo"]).round(0)
    t.to_csv(saida / "B_por_jornal.csv", index=False)
    res["B_no_ambito"] = prop(b["no_ambito"].sum(), len(b))
    print(f"Eram eleições portuguesas: {res['B_no_ambito']}")
    print(f"Por jornal (universo = 'sem_tipo' do corpus):\n{t.to_string(index=False)}")
    print(f"Tipos reais dessas notícias: {b[b['no_ambito']]['real_tipo'].value_counts().to_dict()}")
    perdas = b[b["no_ambito"]]
    perdas[["id", "fonte", "data_pub", "titulo", "real_tipo", "respostas", "notas", "link_arquivo"]].to_csv(saida / "perdas_B.csv", index=False)
    return b


def avaliar_a(v, recolha, saida, res, n_rejeitadas):
    a = v[v["grupo"] == "A_rejeitada_pre_filtro"].copy()
    a["no_ambito"] = a["real_ambito"] == "s"
    print("\n" + "=" * 78 + "\nA  REVOCAÇÃO DO PRÉ-FILTRO (notícias que o pré-filtro rejeitou)\n" + "=" * 78)
    t = tabela_prop(a, "fonte", "no_ambito")
    t["universo"] = t["grupo"].map(n_rejeitadas)
    t["perdidas_estimadas"] = (t["p"] * t["universo"]).round(0)
    t.to_csv(saida / "A_por_jornal.csv", index=False)
    res["A_no_ambito"] = prop(a["no_ambito"].sum(), len(a))
    print(f"Eram eleições portuguesas: {res['A_no_ambito']}")
    print(f"Por jornal (universo = rejeitadas com URL válido):\n{t.to_string(index=False)}")
    print(f"Tipos reais: {a[a['no_ambito']]['real_tipo'].value_counts().to_dict()}")

    # teria o filtro aceitado estas notícias? (separa a perda do pré-filtro da do filtro)
    rej = pd.read_json(recolha / "rejeitadas.jsonl", lines=True)
    rej = rej[rej["estado"] == "ok"].set_index("url")
    perdas = a[a["no_ambito"]].copy()
    cls = [classificar({**rej.loc[u].to_dict(), "seccao_url": rej.loc[u].get("seccao_url")}) for u in perdas["url"]]
    perdas["filtro_diria_exclusao"] = [x["exclusao"] or "aceita" for x in cls]
    perdas["filtro_diria_tipo"] = [x["tipo"] for x in cls]
    print(f"Se o filtro tivesse visto estas {len(perdas)}: {perdas['filtro_diria_exclusao'].value_counts().to_dict()}")
    perdas["filtro_acertaria_tipo"] = perdas["filtro_diria_tipo"] == perdas["real_tipo"]
    res["A_perdidas_filtro_aceitaria"] = int((perdas["filtro_diria_exclusao"] == "aceita").sum())
    perdas[["id", "fonte", "data_pub", "titulo", "real_tipo", "filtro_diria_exclusao", "filtro_diria_tipo", "respostas",
            "notas", "link_arquivo"]].to_csv(saida / "perdas_A.csv", index=False)
    return a


def extrapolar(c, b, a, n_class, n_sem_tipo, n_rej, res, verbose=True):
    """Quantas notícias no âmbito (com tipo) há, quantas se perdem em cada passo, e a revocação, com bootstrap."""
    rng = np.random.default_rng(SEMENTE)
    pesos_c = c.groupby("fonte")["no_ambito"].agg(["sum", "count"])
    pb = b.groupby("fonte")["no_ambito"].agg(["sum", "count"])
    pa = a.groupby("fonte")["no_ambito"].agg(["sum", "count"])

    def uma(rng):
        achadas = perd_b = perd_a = 0.0
        for j in JORNAIS:
            def taxa(t):
                k, n = t.loc[j]
                return rng.binomial(n, k / n) / n if rng is not None else k / n
            achadas += n_class[j] * taxa(pesos_c)
            perd_b += n_sem_tipo[j] * taxa(pb)
            perd_a += n_rej[j] * taxa(pa)
        return achadas, perd_b, perd_a

    ponto = uma(None)
    boot = np.array([uma(rng) for _ in range(N_BOOT)])

    def ic(x):
        return [round(float(np.percentile(x, 2.5))), round(float(np.percentile(x, 97.5)))]
    rec_f = boot[:, 0] / (boot[:, 0] + boot[:, 1])
    rec_t = boot[:, 0] / boot.sum(axis=1)
    (print if verbose else (lambda *x, **k: None))("\n" + "=" * 78 + "\nEXTRAPOLAÇÃO PARA O UNIVERSO (corpus antes de deduplicar; estimativa)\n" + "=" * 78)
    (print if verbose else (lambda *x, **k: None))(f"Classificadas pelo filtro e realmente no âmbito: {ponto[0]:.0f} IC95 {ic(boot[:, 0])}  (de {sum(n_class.values())})")
    (print if verbose else (lambda *x, **k: None))(f"Perdidas em 'sem_tipo' (B): {ponto[1]:.0f} IC95 {ic(boot[:, 1])}  (de {sum(n_sem_tipo.values())})")
    (print if verbose else (lambda *x, **k: None))(f"Perdidas no pré-filtro (A): {ponto[2]:.0f} IC95 {ic(boot[:, 2])}  (de {sum(n_rej.values())})")
    r1, r2 = ponto[0] / (ponto[0] + ponto[1]), ponto[0] / sum(ponto)
    (print if verbose else (lambda *x, **k: None))(f"Revocação do filtro (só o passo 'sem_tipo'): {r1:.3f} IC95 [{np.percentile(rec_f, 2.5):.3f}, {np.percentile(rec_f, 97.5):.3f}]")
    (print if verbose else (lambda *x, **k: None))(f"Revocação total do pipeline (pré-filtro + filtro): {r2:.3f} IC95 [{np.percentile(rec_t, 2.5):.3f}, {np.percentile(rec_t, 97.5):.3f}]")
    (print if verbose else (lambda *x, **k: None))("Não medidas: perdas por 'internacional', 'texto_curto', 'fora_ambito' e 'estrangeiro' (não amostradas); "
          "assume-se que as rejeitadas sem texto têm a mesma taxa que as com texto.")
    resultado = {
        "achadas": [round(ponto[0]), *ic(boot[:, 0])], "perdidas_B": [round(ponto[1]), *ic(boot[:, 1])],
        "perdidas_A": [round(ponto[2]), *ic(boot[:, 2])],
        "revocacao_filtro": [round(r1, 3), round(float(np.percentile(rec_f, 2.5)), 3), round(float(np.percentile(rec_f, 97.5)), 3)],
        "revocacao_total": [round(r2, 3), round(float(np.percentile(rec_t, 2.5)), 3), round(float(np.percentile(rec_t, 97.5)), 3)]}
    if not verbose:
        return resultado
    res["extrapolacao"] = resultado
    # por jornal: a taxa de perda difere entre jornais? (importa para a P2, D017)
    (print if verbose else (lambda *x, **k: None))("\nPor jornal (estimativa): achadas / perdidas B / perdidas A / revocação total")
    linhas = []
    for j in JORNAIS:
        ach = n_class[j] * pesos_c.loc[j, "sum"] / pesos_c.loc[j, "count"]
        pbj = n_sem_tipo[j] * pb.loc[j, "sum"] / pb.loc[j, "count"]
        paj = n_rej[j] * pa.loc[j, "sum"] / pa.loc[j, "count"]
        linhas.append({"fonte": j, "achadas": round(ach), "perdidas_B": round(pbj), "perdidas_A": round(paj),
                       "revocacao_total": round(ach / (ach + pbj + paj), 3)})
    t = pd.DataFrame(linhas)
    t.to_csv(Path("data/avaliacao_filtro") / "extrapolacao_por_jornal.csv", index=False)
    (print if verbose else (lambda *x, **k: None))(t.to_string(index=False))
    return resultado


def sensibilidade_extrapolacao(c, b, a, n_class, n_sem_tipo, n_rej, res, saida):
    """A estimativa depende de quem anotou? Repete a extrapolação sem as respostas únicas de cada anotador."""
    print("\n" + "=" * 78 + "\nSENSIBILIDADE DA EXTRAPOLAÇÃO AO ANOTADOR (sem as notícias anotadas só por ele)\n" + "=" * 78)
    linhas = []
    for nome in ["(todos)", "david", "diogo", "goncalo", "joao"]:
        sub = [d if nome == "(todos)" else d[d["anotador"] != nome] for d in (c, b, a)]
        r = extrapolar(*sub, n_class, n_sem_tipo, n_rej, {}, verbose=False)
        linhas.append({"sem": nome, "n_C": len(sub[0]), "n_B": len(sub[1]), "n_A": len(sub[2]),
                       "prec_ambito_C": round(sub[0]["no_ambito"].mean(), 3), "taxa_s_B": round(sub[1]["no_ambito"].mean(), 3),
                       "taxa_s_A": round(sub[2]["no_ambito"].mean(), 3),
                       "perdidas_B": r["perdidas_B"][0], "perdidas_A": r["perdidas_A"][0],
                       "perdidas_A_ic": f"{r['perdidas_A'][1]}-{r['perdidas_A'][2]}",
                       "revocacao_filtro": r["revocacao_filtro"][0], "revocacao_total": r["revocacao_total"][0],
                       "revocacao_total_ic": f"{r['revocacao_total'][1]}-{r['revocacao_total'][2]}"})
    t = pd.DataFrame(linhas)
    t.to_csv(saida / "extrapolacao_sensibilidade_anotador.csv", index=False)
    print(t.to_string(index=False))
    res["extrapolacao_sensibilidade_anotador"] = linhas


def efeito_anotador(v, respostas, c, res, saida):
    """Um anotador marcou "s" mais vezes: isso pesa nos resultados?"""
    print("\n" + "=" * 78 + "\nEFEITO DO ANOTADOR\n" + "=" * 78)
    chave = v.set_index("id")[["grupo", "filtro_tipo"]]
    r = respostas.merge(chave, left_on="id", right_index=True)
    r["s"] = r["resposta"] != "n"
    r["grupo_curto"] = r["grupo"].str[0]
    tab = r.pivot_table(index="anotador", columns="grupo_curto", values="s", aggfunc=["mean", "count"])
    tab.to_csv(saida / "anotador_taxa_s.csv")
    print("Taxa de 's' por anotador e grupo (A rejeitadas, B sem_tipo, C classificadas):")
    print(tab.round(3).to_string())
    linhas = []
    for g in "ABC":
        sub = r[r["grupo_curto"] == g]
        cont = sub.groupby("anotador")["s"].agg(["sum", "count"])
        cont["nao"] = cont["count"] - cont["sum"]
        chi2, p, _, _ = chi2_contingency(cont[["sum", "nao"]].values)
        linha = {"grupo": g, "p_chi2_4_anotadores": round(float(p), 4)}
        for nome in cont.index:
            k, n = cont.loc[nome, "sum"], cont.loc[nome, "count"]
            k2, n2 = cont["sum"].sum() - k, cont["count"].sum() - n
            linha[f"p_fisher_{nome}_vs_resto"] = round(float(fisher_exact([[k, n - k], [k2, n2 - k2]])[1]), 4)
        linhas.append(linha)
    t = pd.DataFrame(linhas)
    t.to_csv(saida / "anotador_testes.csv", index=False)
    print("\nTestes (p-values; com 4-6 comparações por grupo, p < 0,01 é mais fiável que p < 0,05):")
    print(t.to_string(index=False))

    # sensibilidade: a precisão do filtro no C sem cada anotador
    print("\nPrecisão do âmbito no C (e tipo certo) deixando de fora cada anotador:")
    cc = c.set_index("id")
    sens = []
    for nome in ["(todos)", *sorted(c["anotador"].unique())]:
        sub = c if nome == "(todos)" else c[c["anotador"] != nome]
        sens.append({"sem": nome, "n": len(sub), "ambito": round(sub["no_ambito"].mean(), 3),
                     "tipo_certo": round(sub["tipo_certo"].mean(), 3)})
    sens = pd.DataFrame(sens)
    sens["sem"] = sens["sem"].replace({"todos": "as comuns"})
    sens.to_csv(saida / "anotador_sensibilidade_C.csv", index=False)
    print(sens.to_string(index=False))
    # precisão do filtro medida só pelas respostas de cada anotador no C (inclui as comuns)
    rc = r[r["grupo_curto"] == "C"]
    rc = rc.assign(ambito=rc["s"], tipo_certo=(rc["resposta"] == "s:" + rc["filtro_tipo"]))
    t = rc.groupby("anotador").agg(n=("id", "size"), ambito=("ambito", "mean"), tipo_certo=("tipo_certo", "mean")).round(3)
    t.to_csv(saida / "anotador_precisao_C.csv")
    print("\nPrecisão do filtro vista por cada anotador (as suas respostas no C, incluindo comuns):")
    print(t.to_string())
    res["anotador_sensibilidade_C"] = sens.to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/avaliacao_filtro"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    args = ap.parse_args()

    v, respostas, corpus = carregar(args)
    split = pd.read_csv(args.split, keep_default_na=False, usecols=["fonte", "para_classificacao", "a"])
    split["para_classificacao"] = split["para_classificacao"].astype(str) == "True"
    cand = pd.read_csv(args.recolha / "candidatos.csv", usecols=["fonte", "exclusao", "pre_filtro"])
    n_rej = cand[cand["exclusao"].isna() & ~cand["pre_filtro"]]["fonte"].value_counts().to_dict()
    todo = pd.read_csv(args.recolha / "corpus.csv", usecols=["fonte", "exclusao", "para_classificacao"], keep_default_na=False)
    n_sem_tipo = todo[todo["exclusao"] == "sem_tipo"]["fonte"].value_counts().to_dict()
    n_class = todo[todo["para_classificacao"].astype(str) == "True"]["fonte"].value_counts().to_dict()

    res = {}
    c = avaliar_c(v, corpus, split, args.pasta, res)
    b = avaliar_b(v, corpus, args.pasta, res, n_sem_tipo)
    a = avaliar_a(v, args.recolha, args.pasta, res, n_rej)
    extrapolar(c, b, a, n_class, n_sem_tipo, n_rej, res)
    sensibilidade_extrapolacao(c, b, a, n_class, n_sem_tipo, n_rej, res, args.pasta)
    efeito_anotador(v, respostas, c, res, args.pasta)
    (args.pasta / "avaliacao.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
