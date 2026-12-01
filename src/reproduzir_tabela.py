"""Reproduz a tabela principal de resultados do artigo (Tabela de classificação no teste) com UM comando:

    python -m src.reproduzir_tabela

O quê: lê as previsões guardadas dos 7 modelos no conjunto de teste (resultados/teste_a/predicoes.csv: url, grupo,
rótulo verdadeiro e previsão de cada modelo; sem texto) e recalcula F1-macro, exatidão, IC por bootstrap (2000
repetições, semente 42), F1 por classe, matrizes de confusão e comparações (McNemar exato + Holm), com o código
do próprio teste (src/teste_a.py, comando `medir`).

Não treina nenhum modelo e não lê o corpus: o teste foi aberto uma só vez (data/teste_aberto.lock) e isto só
repete as contas sobre as previsões então gravadas. Demora segundos.

Cria data/teste_a/ se não existir e copia para lá as previsões. Se já existir um predicoes.csv diferente, recusa.
Saída: data/teste_a/{metricas,metricas_por_classe,matrizes_confusao,comparacoes}.csv e resultado.md.
"""

import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ORIGEM = Path("resultados/teste_a/predicoes.csv")
PASTA = Path("data/teste_a")


def main():
    if not ORIGEM.exists():
        raise SystemExit(f"Falta {ORIGEM}. Corra o comando na raiz do repositório.")
    PASTA.mkdir(parents=True, exist_ok=True)
    destino = PASTA / "predicoes.csv"
    if destino.exists() and not filecmp.cmp(ORIGEM, destino, shallow=False):
        raise SystemExit(f"RECUSADO: {destino} existe e é diferente de {ORIGEM}. Não se sobrepõe um resultado diferente.")
    if not destino.exists():
        shutil.copyfile(ORIGEM, destino)
    r = subprocess.run([sys.executable, "-m", "src.teste_a", "medir"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"O cálculo falhou:\n{r.stdout}\n{r.stderr[-1500:]}")
    m = pd.read_csv(PASTA / "metricas.csv")
    print(f"Tabela principal (teste, n = {int(m['n'].iloc[0])}; IC95 por bootstrap de notícias, 2000 repetições)\n")
    print(f"{'id':4s} {'modelo':58s} {'F1-macro':>9s}  {'IC95':>17s}")
    for r in m.itertuples():
        print(f"{r.id:4s} {r.modelo[:58]:58s} {r.f1_macro:9.4f}  [{r.f1_macro_ic_lo:.4f}; {r.f1_macro_ic_hi:.4f}]")
    print(f"\nFicheiros em {PASTA}/: metricas.csv, metricas_por_classe.csv, matrizes_confusao.csv, comparacoes.csv, resultado.md")


if __name__ == "__main__":
    main()
