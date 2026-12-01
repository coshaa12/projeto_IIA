"""Compara a classificação das 51 falhas do T9 feita pelos autores com a do assistente de IA.

Dois usos:
  python -m src.analisa_t9_revisao
      lê resultados/t9/classificacao_t9.csv (n, revisor, titulo, categoria dos autores, "rótulo certo?" dos autores,
      categoria do assistente) e imprime concordância, kappa de Cohen, contagens e discordâncias.
  python -m src.analisa_t9_revisao --juntar <pasta_csv>
      (só no projeto original) junta as folhas devolvidas (*_feito-Casos.csv, convertidas do .xlsx) com
      a chave das revisões (CHAVE, abaixo) e escreve resultados/t9/classificacao_t9.csv. Os comentários
      livres dos revisores não passam para o CSV público.
Só casos do desenvolvimento; não toca em dados de teste.
"""
import collections
import csv
import glob
import sys
from pathlib import Path

COMBINADO = Path("resultados/t9/classificacao_t9.csv")
CHAVE = Path("docs/revisao_t9_xlsx/chave_t9_nao_enviar.csv")


def juntar(pasta):
    chave = {int(r["n"]): r for r in csv.DictReader(open(CHAVE, encoding="utf-8"))}
    linhas = []
    for f in sorted(glob.glob(pasta + "/*_feito-Casos.csv")):
        nome = f.split("revisao_t9_")[1].split("_feito")[0]
        for r in list(csv.reader(open(f, encoding="utf-8")))[1:]:
            n = int(r[0])
            linhas.append(dict(n=n, revisor=nome, titulo=r[3], categoria_autores=r[7].split()[0] if r[7].strip() else "",
                               rotulo_certo_autores=r[8].strip(), categoria_assistente=chave[n]["categoria_claude"]))
    linhas.sort(key=lambda x: x["n"])
    assert [x["n"] for x in linhas] == list(range(1, 52)), "faltam casos"
    COMBINADO.parent.mkdir(parents=True, exist_ok=True)
    with open(COMBINADO, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader(); w.writerows(linhas)
    print(f"gravado {COMBINADO} ({len(linhas)} casos)")


def analisar():
    rows = {int(r["n"]): r for r in csv.DictReader(open(COMBINADO, encoding="utf-8"))}
    ca = lambda n: rows[n]["categoria_assistente"]
    cg = lambda n: rows[n]["categoria_autores"]
    val = [n for n in range(1, 52) if cg(n)]
    print("sem categoria:", [n for n in range(1, 52) if not cg(n)])
    conc = sum(ca(n) == cg(n) for n in val); N = len(val); po = conc / N
    print(f"concordância exata das 6 categorias: {conc}/{N} = {po:.3f}")
    cats = sorted(set(ca(n) for n in val) | set(cg(n) for n in val))
    pa = collections.Counter(ca(n) for n in val); pb = collections.Counter(cg(n) for n in val)
    pe = sum(pa[c] * pb[c] for c in cats) / N ** 2
    print(f"kappa de Cohen (assistente vs autores, 6 categorias): {(po - pe) / (1 - pe):.3f}  (po={po:.3f}, pe={pe:.3f})")
    bin_ = lambda c: c in "123"
    cb = sum(bin_(ca(n)) == bin_(cg(n)) for n in val)
    print(f"concordância 1-3 vs 4-6: {cb}/{N} = {cb / N:.3f}")
    print("contagens assistente (51):", sorted(collections.Counter(ca(n) for n in range(1, 52)).items()))
    print("contagens autores    (49):", sorted(collections.Counter(cg(n) for n in val).items()))
    print("rótulo certo? (autores):", collections.Counter(rows[n]["rotulo_certo_autores"] for n in range(1, 52)))
    print("\nDISCORDÂNCIAS (# | revisor | assistente -> autores | rótulo certo? | título)")
    for n in range(1, 52):
        if ca(n) != cg(n):
            print(f"{n:>2} | {rows[n]['revisor']} | {ca(n)} -> {cg(n) or '-'} | {rows[n]['rotulo_certo_autores']} | {rows[n]['titulo'][:70]}")
    print('\nIncoerências categoria vs "rótulo certo?":')
    for n in range(1, 52):
        c, k = cg(n), rows[n]["rotulo_certo_autores"]
        if c and ((c in "123" and k == "Sim") or (c in "456" and k == "Não")):
            print(f"{n:>2} | {rows[n]['revisor']} | cat {c} mas rótulo certo={k}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--juntar":
        juntar(sys.argv[2])
    analisar()
