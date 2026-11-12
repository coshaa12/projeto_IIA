"""T8b: deteção de picos de cobertura (série semanal) e comparação com o calendário eleitoral.

Método: contagem semanal de notícias (as 18 757 com tipo); linha de base = mediana móvel centrada (27 semanas);
pico = semana com z >= K, em que z = (contagem - mediana) / max(1,4826*MAD, raiz(mediana), 1), e máximo local.
Um pico está "explicado" se a semana tocar a janela [-21, +7] dias à volta de uma eleição (qualquer tipo; na série por
tipo, só desse tipo). Como o calendário cobre uma fração grande do tempo, compara-se com o acaso: a fração das semanas
que tocam uma janela, e um teste de permutação (deslocar a série inteira, em rotação, por um número aleatório de semanas).
Uso: python -m src.picos [--k 3.5]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.caracterizar import COR, COR_AJUSTE, LARGURA, NOMES_TIPO, TINTA_2
from src.split import ELEICOES

JANELA = (-21, 7)
SEMANAS_BASE = 27
SEMENTE = 42
N_PERM = 5000


def semanal(datas):
    s = datas.dt.to_period("W-SUN").value_counts()
    idx = pd.period_range("2015-01-01", "2024-12-31", freq="W-SUN")
    return s.reindex(idx, fill_value=0).sort_index()


def zscore(s):
    med = s.rolling(SEMANAS_BASE, center=True, min_periods=SEMANAS_BASE // 2).median()
    mad = (s - med).abs().rolling(SEMANAS_BASE, center=True, min_periods=SEMANAS_BASE // 2).median()
    esc = np.maximum.reduce([1.4826 * mad, np.sqrt(med.clip(lower=1)), np.ones(len(s))])
    return (s - med) / esc, med


def picos(s, k):
    z, med = zscore(s)
    loc = (s >= s.shift(1, fill_value=0)) & (s >= s.shift(-1, fill_value=0))
    return s.index[(z >= k) & loc], z


def toca_janela(semana, datas):
    ini, fim = semana.start_time, semana.end_time
    return any(ini <= pd.Timestamp(d) + pd.Timedelta(days=JANELA[1]) and fim >= pd.Timestamp(d) + pd.Timedelta(days=JANELA[0])
               for d in datas)


def avaliar(s, datas, k, rng):
    pk, z = picos(s, k)
    cobertas = np.array([toca_janela(w, datas) for w in s.index])
    expl = np.array([toca_janela(w, datas) for w in pk])
    eleicoes_com_pico = [d for d in datas if any(
        w.start_time <= pd.Timestamp(d) + pd.Timedelta(days=JANELA[1]) and w.end_time >= pd.Timestamp(d) + pd.Timedelta(days=JANELA[0])
        for w in pk)]
    # permutação: rodar a série (mantém a forma, desfaz a relação com o calendário)
    zv = (z >= k).values & ((s >= s.shift(1, fill_value=0)) & (s >= s.shift(-1, fill_value=0))).values
    prec_perm = []
    for _ in range(N_PERM):
        r = rng.integers(10, len(s) - 10)
        zr = np.roll(zv, r)
        if zr.sum():
            prec_perm.append(cobertas[zr].mean())
    return dict(k=k, n_picos=len(pk), explicados=int(expl.sum()), precisao=expl.mean() if len(pk) else np.nan,
                semanas_cobertas=cobertas.mean(), revocacao=len(eleicoes_com_pico) / len(datas),
                n_eleicoes=len(datas), prec_acaso_media=float(np.mean(prec_perm)),
                p_perm=float((np.array(prec_perm) >= (expl.mean() if len(pk) else 0)).mean())), pk, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=3.5)
    ap.add_argument("--split", default="data/split/split.csv")
    ap.add_argument("--pasta", default="data/picos")
    a = ap.parse_args()
    Path(a.pasta).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.split)
    df = df[(~df["duplicado"]) & df["para_classificacao"] & df["tipo"].notna()].copy()
    df["data"] = pd.to_datetime(df["data_pub"], errors="coerce")
    df = df.dropna(subset=["data"])
    rng = np.random.default_rng(SEMENTE)
    todas = sorted(d for v in ELEICOES.values() for d in v)
    linhas, picos_k = [], {}
    series = {"todos": (semanal(df["data"]), todas)}
    for t in ELEICOES:
        series[t] = (semanal(df.loc[df["tipo"] == t, "data"]), ELEICOES[t])
    for nome, (s, datas) in series.items():
        for k in (3.0, 3.5, 4.0, 5.0):
            r, pk, z = avaliar(s, datas, k, rng)
            linhas.append(dict(serie=nome, **r))
            if k == a.k:
                picos_k[nome] = (s, pk, z)
    res = pd.DataFrame(linhas)
    res.to_csv(Path(a.pasta) / "avaliacao_picos.csv", index=False)
    print(res.round(3).to_string())

    # lista dos picos da série total com os títulos mais frequentes (para interpretar os não explicados)
    s, pk, z = picos_k["todos"]
    saidas = []
    for w in pk:
        sub = df[(df["data"] >= w.start_time) & (df["data"] <= w.end_time)]
        saidas.append(dict(semana=str(w.start_time.date()), n=int(s[w]), z=round(float(z[w]), 1), explicado=toca_janela(w, todas),
                           tipos=sub["tipo"].value_counts().head(2).to_dict(), exemplo=sub["titulo"].iloc[0][:80]))
    pd.DataFrame(saidas).to_csv(Path(a.pasta) / f"picos_total_k{a.k}.csv", index=False)
    print(pd.DataFrame(saidas).to_string())

    s, pk, z = picos_k["todos"]
    fig, ax = plt.subplots(figsize=(LARGURA, 2.4))
    x = s.index.to_timestamp()
    ax.plot(x, s.values, color=COR, lw=0.9)
    for d in todas:
        ax.axvspan(pd.Timestamp(d) + pd.Timedelta(days=JANELA[0]), pd.Timestamp(d) + pd.Timedelta(days=JANELA[1]),
                   color=TINTA_2, alpha=0.15, lw=0)
    ax.plot(pk.to_timestamp(), s[pk].values, "v", color=COR_AJUSTE, ms=4)
    ax.set_ylabel("Notícias por semana")
    ax.set_xlabel("Semana (sombreado: de 21 dias antes a 7 dias depois de cada eleição; ▼ pico)")
    ax.set_ylim(0, None)
    fig.savefig("relatorio/figuras/picos.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
