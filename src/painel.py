"""Painel de resultados (extra T12): um único ficheiro HTML, sem bibliotecas nem rede, que se abre com duplo clique.

    python -m src.painel            # escreve painel/painel.html

Junta, a partir de ficheiros já calculados pelo pipeline (nada é recalculado, exceto a série semanal e os picos,
que usam as funções de src/picos.py sobre o split):
  - cronologia: notícias por semana (total e por tipo de eleição), picos (z >= 3,5) e janelas das eleições;
  - grupos temáticos por jornal (k-médias, k = 8) com IC95 de Wilson e diferença para os restantes jornais;
  - classificação no teste (F1-macro com IC95 dos 7 modelos, matriz de confusão do SVM principal);
  - partidos e candidatos mais mencionados, por tipo de eleição e por jornal;
  - análise de falhas (T9): contagens dos autores e do assistente e a concordância.
O HTML leva só números agregados e os títulos dos picos da série total (como o artigo). O desenho está em
src/painel_modelo.html; este ficheiro só reúne os dados e escreve o painel.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.picos import JANELA, picos, semanal, toca_janela, zscore
from src.split import ELEICOES

K_PICOS = 3.5
TIPOS = ["autarquicas", "europeias", "legislativas", "presidenciais", "regionais"]
JORNAIS = ["dn", "expresso", "jn", "observador", "publico", "rtp"]
# nomes dos grupos, por ordem decrescente de tamanho (os da tabela de grupos do artigo)
NOMES_GRUPOS = ["Presidenciais e figuras", "Política partidária", "Candidaturas locais", "Voto e lei eleitoral",
                "Programas e medidas", "Sondagens", "Debates e meios", "Europeias e UE"]
SAIDA = Path("painel/painel.html")


def cronologia():
    df = pd.read_csv("data/split/split.csv")
    df = df[(~df["duplicado"]) & df["para_classificacao"] & df["tipo"].notna()].copy()
    df["data"] = pd.to_datetime(df["data_pub"], errors="coerce")
    df = df.dropna(subset=["data"])
    ex = pd.read_csv("data/picos/picos_total_k3.5.csv").set_index("semana")
    todas = sorted(d for v in ELEICOES.values() for d in v)
    series = {"todos": (semanal(df["data"]), todas)}
    for t in TIPOS:
        series[t] = (semanal(df.loc[df["tipo"] == t, "data"]), ELEICOES[t])
    semanas = [str(p.start_time.date()) for p in series["todos"][0].index]
    out = {"semanas": semanas, "series": {}, "picos": {}, "eleicoes": {}, "janela": list(JANELA)}
    for nome, (s, datas) in series.items():
        pk, z = picos(s, K_PICOS)
        out["series"][nome] = [int(v) for v in s.values]
        out["eleicoes"][nome] = [str(d) for d in datas]
        lista = []
        for w in pk:
            i = int(s.index.get_loc(w))
            item = {"i": i, "n": int(s[w]), "z": round(float(z[w]), 1), "explicado": bool(toca_janela(w, datas))}
            if nome == "todos":
                chave = semanas[i]
                item["exemplo"] = str(ex.loc[chave, "exemplo"]) if chave in ex.index else ""
                item["tipos"] = ex.loc[chave, "tipos"] if chave in ex.index else ""
            lista.append(item)
        out["picos"][nome] = lista
        # eleições com pelo menos um pico na janela
        out.setdefault("eleicoes_com_pico", {})[nome] = sum(
            any(w.start_time <= pd.Timestamp(d) + pd.Timedelta(days=JANELA[1]) and w.end_time >= pd.Timestamp(d) + pd.Timedelta(days=JANELA[0])
                for w in pk) for d in datas)
    # eleições sem pico na série total, por tipo (para o texto do painel)
    pk_tot, _ = picos(series["todos"][0], K_PICOS)
    sem = {}
    for tipo, ds in ELEICOES.items():
        for d in ds:
            tem = any(w.start_time <= pd.Timestamp(d) + pd.Timedelta(days=JANELA[1]) and w.end_time >= pd.Timestamp(d) + pd.Timedelta(days=JANELA[0])
                      for w in pk_tot)
            if not tem:
                sem[tipo] = sem.get(tipo, 0) + 1
    out["sem_pico_total_por_tipo"] = sem
    av = pd.read_csv("data/picos/avaliacao_picos.csv")
    av = av[av["k"] == K_PICOS].set_index("serie")
    out["avaliacao"] = {s: {"n_picos": int(r.n_picos), "explicados": int(r.explicados), "n_eleicoes": int(r.n_eleicoes),
                            "acaso": round(float(r.prec_acaso_media), 3)} for s, r in av.iterrows()}
    return out


def grupos():
    desc = Path("data/agrupamento_limpo/descricao_kmeans_emb_mascara_8.md").read_text(encoding="utf-8")
    tam = {}
    for m in re.finditer(r"## Grupo (\d+) — (\d+) notícias \(([\d.]+)%\)\n\n\*\*Termos:\*\* ([^\n]+)", desc):
        tam[int(m.group(1))] = (int(m.group(2)), float(m.group(3)), [x.strip() for x in m.group(4).split(",")][:5])
    ordem = sorted(tam, key=lambda g: -tam[g][0])
    d = pd.read_csv("data/agrupamento_limpo/ic_fonte_kmeans_emb_mascara_8.csv")
    gr = []
    for rank, g in enumerate(ordem):
        celulas = {}
        for r in d[d["grupo"] == g].itertuples():
            celulas[r.valor] = {"frac": r.frac, "lo": r.lo, "hi": r.hi, "dif": r.dif, "dif_lo": r.dif_lo, "dif_hi": r.dif_hi,
                                "sig": bool(r.sig), "k": int(r.k), "n": int(r.n)}
        gr.append({"id": g, "nome": NOMES_GRUPOS[rank], "n": tam[g][0], "pct": tam[g][1], "termos": tam[g][2], "celulas": celulas})
    return {"grupos": gr, "jornais": JORNAIS, "n_jornal": {j: int(d[d["valor"] == j]["n"].iloc[0]) for j in JORNAIS},
            "n_sig": int(d["sig"].sum()), "n_cel": int(len(d))}


def classificacao():
    m = pd.read_csv("data/teste_a/metricas.csv")
    modelos = [{"id": r.id, "nome": r.modelo, "f1": r.f1_macro, "lo": r.f1_macro_ic_lo, "hi": r.f1_macro_ic_hi,
                "acc": r.exatidao} for r in m.itertuples()]
    c = pd.read_csv("data/teste_a/matrizes_confusao.csv")
    c = c[c["id"] == "M2"]
    mat = [[int(c[(c["real"] == a) & (c["previsto"] == b)]["n"].iloc[0]) for b in TIPOS] for a in TIPOS]
    pc = pd.read_csv("data/teste_a/metricas_por_classe.csv")
    pc = pc[pc["id"] == "M2"].set_index("classe")
    por_classe = {t: {"p": float(pc.loc[t, "precisao"]), "r": float(pc.loc[t, "revocacao"]), "f1": float(pc.loc[t, "f1"]),
                      "n": int(pc.loc[t, "n_verdadeiro"])} for t in TIPOS}
    return {"modelos": modelos, "classes": TIPOS, "matriz": mat, "por_classe": por_classe,
            "n": int(m["n"].iloc[0])}


def entidades():
    a = pd.read_csv("data/extracao/entidades/agregado.csv")
    out = {}
    for tarefa in ("partido", "candidato"):
        t = a[a["tarefa"] == tarefa]
        out[tarefa] = {}
        for dim, cols in (("tipo", TIPOS), ("jornal", JORNAIS)):
            s = t[t["dimensao"] == dim]
            total = s.groupby("entidade")["n"].sum().sort_values(ascending=False)
            top = list(total.head(10).index)
            linhas = []
            for e in top:
                cel = {}
                for c in cols:
                    r = s[(s["grupo"] == c) & (s["entidade"] == e)]
                    base = s[s["grupo"] == c]["n_noticias_grupo"]
                    n_base = int(base.iloc[0]) if len(base) else 0
                    cel[c] = {"p": float(r["proporcao"].iloc[0]) if len(r) else 0.0, "n": int(r["n"].iloc[0]) if len(r) else 0,
                              "base": n_base}
                linhas.append({"nome": e, "celulas": cel})
            out[tarefa][dim] = {"colunas": cols, "linhas": linhas}
    return out


def falhas():
    rows = list(csv.DictReader(open("resultados/t9/classificacao_t9.csv", encoding="utf-8")))
    aut = {c: sum(r["categoria_autores"] == c for r in rows) for c in "123456"}
    ass = {c: sum(r["categoria_assistente"] == c for r in rows) for c in "123456"}
    val = [r for r in rows if r["categoria_autores"]]
    conc = sum(r["categoria_autores"] == r["categoria_assistente"] for r in val)
    N = len(val)
    pa = {c: sum(r["categoria_assistente"] == c for r in val) for c in "123456"}
    pb = {c: sum(r["categoria_autores"] == c for r in val) for c in "123456"}
    pe = sum(pa[c] * pb[c] for c in "123456") / N ** 2
    binar = sum((r["categoria_autores"] in "123") == (r["categoria_assistente"] in "123") for r in val)
    return {"autores": aut, "assistente": ass, "n_autores": N, "concordam": conc, "kappa": round((conc / N - pe) / (1 - pe), 2),
            "binaria": binar, "total": len(rows)}


def main():
    dados = {"cronologia": cronologia(), "grupos": grupos(), "classificacao": classificacao(), "entidades": entidades(),
             "falhas": falhas(), "n_corpus": int(len(pd.read_csv("data/embeddings/urls.csv")))}
    modelo = Path("src/painel_modelo.html").read_text(encoding="utf-8")
    html = modelo.replace("/*DADOS*/null", json.dumps(dados, ensure_ascii=False, separators=(",", ":")))
    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text(html, encoding="utf-8")
    print(f"{SAIDA}: {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
