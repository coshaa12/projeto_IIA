"""T8b (D049): entidades mais mencionadas por tipo de eleição e por jornal.

Corre o extrator v1 congelado (src/extrair.py; recusa-se a correr se o sha256 mudar) sobre as notícias com
`para_classificacao == True` (texto cortado às 1 200 palavras, como na avaliação D044) e agrega, por grupo, o número e a
proporção de notícias que mencionam cada partido (`partidos_dic`) e cada candidato (`cand_uniao`). Só presença, não menções.

Uso:
    python -m src.entidades --amostra 200     # ensaio, saída em data/extracao/entidades_ensaio/
    python -m src.entidades                   # corpus completo, saída em data/extracao/entidades/
"""

import argparse
import hashlib
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

SHA_V1 = "2d70764c119d38fb67badaec3f9ac202195cdca624f1885aeb9f00ccb570258f"
MAX_PALAVRAS = 1200
TOP = 10
_nlp = None


def cortar(texto):
    return " ".join(str(texto or "").split()[:MAX_PALAVRAS])  # igual a src/avaliar_extracao.py


def _iniciar():
    global _nlp
    import spacy
    _nlp = spacy.load("pt_core_news_sm", disable=["lemmatizer"])


def _trabalho(par):
    from src.extrair import extrair
    url, texto = par
    x = extrair(cortar(texto), _nlp)
    x["cand_uniao"] = list(dict.fromkeys(x["cand_contexto"] + x["cand_figuras"]))
    return url, x


def carregar(recolha, split, amostra=None):
    s = pd.read_csv(split, keep_default_na=False, low_memory=False, usecols=["url", "fonte", "tipo", "para_classificacao"])
    s = s[s["para_classificacao"].astype(str) == "True"].reset_index(drop=True)
    t = pd.read_json(recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    d = s.merge(t, on="url", how="left").dropna(subset=["texto"]).reset_index(drop=True)
    if amostra:
        d = d.sample(n=amostra, random_state=42).reset_index(drop=True)
    return d


def extrair_todas(d, processos):
    t0, out = time.time(), {}
    with Pool(processos, initializer=_iniciar) as p:
        for i, (url, x) in enumerate(p.imap(_trabalho, zip(d["url"], d["texto"]), chunksize=25), 1):
            out[url] = x
            if i % 1000 == 0:
                print(f"{i}/{len(d)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"extração feita: {len(d)} notícias em {time.time() - t0:.0f} s", flush=True)
    return out


def agregar(d, ext):
    """Formato longo: dimensao, grupo, tarefa, entidade, n, n_noticias_grupo, proporcao, posicao."""
    linhas, cobertura = [], []
    for dim, col in (("tipo", "tipo"), ("jornal", "fonte")):
        for g, sub in d.groupby(col):
            n = len(sub)
            for tarefa, chave in (("partido", "partidos_dic"), ("candidato", "cand_uniao")):
                cont = {}
                com = 0
                for url in sub["url"]:
                    ents = ext[url][chave]
                    com += bool(ents)
                    for e in ents:
                        cont[e] = cont.get(e, 0) + 1
                cobertura.append({"dimensao": dim, "grupo": g, "tarefa": tarefa, "n_noticias": n, "com_alguma": com, "proporcao": com / n})
                ordem = sorted(cont.items(), key=lambda kv: (-kv[1], kv[0]))
                for pos, (e, c) in enumerate(ordem, 1):
                    linhas.append({"dimensao": dim, "grupo": g, "tarefa": tarefa, "entidade": e, "n": c, "n_noticias_grupo": n,
                                   "proporcao": c / n, "posicao": pos})
    return pd.DataFrame(linhas), pd.DataFrame(cobertura)


def resumo_md(ag, cob, d, ext_n):
    md = ["# T8b: entidades mais mencionadas (D049)", "",
          f"Notícias: {len(d)} (`para_classificacao`), extrator v1 congelado, texto cortado às {MAX_PALAVRAS} palavras. "
          "Só presença por notícia. Candidatos = `cand_uniao` (precisão 0,48 nas 110 anotadas: ler como pessoas políticas em destaque).", ""]
    for dim, titulo in (("tipo", "Por tipo de eleição"), ("jornal", "Por jornal")):
        md += [f"## {titulo}", "", "Notícias com pelo menos um partido / um candidato:", "",
               "| grupo | notícias | com partido | com candidato |", "|---|---|---|---|"]
        c = cob[cob.dimensao == dim]
        for g in sorted(c.grupo.unique()):
            p = c[(c.grupo == g) & (c.tarefa == "partido")].iloc[0]
            k = c[(c.grupo == g) & (c.tarefa == "candidato")].iloc[0]
            md.append(f"| {g} | {int(p.n_noticias)} | {p.proporcao:.3f} | {k.proporcao:.3f} |")
        md.append("")
        for tarefa, nome in (("partido", "partidos"), ("candidato", "candidatos")):
            md += [f"Top {TOP} {nome} (proporção de notícias do grupo que os mencionam):", ""]
            for g in sorted(ag[ag.dimensao == dim].grupo.unique()):
                s = ag[(ag.dimensao == dim) & (ag.grupo == g) & (ag.tarefa == tarefa) & (ag.posicao <= TOP)]
                md.append(f"- **{g}**: " + "; ".join(f"{r.entidade} {r.proporcao:.3f} ({r.n})" for r in s.itertuples()))
            md.append("")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amostra", type=int, default=None, help="ensaio com N notícias (semente 42), saída em entidades_ensaio/")
    ap.add_argument("--processos", type=int, default=6)
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--split", type=Path, default=Path("data/split/split.csv"))
    ap.add_argument("--pasta", type=Path, default=Path("data/extracao"))
    a = ap.parse_args()
    sha = hashlib.sha256(Path("src/extrair.py").read_bytes()).hexdigest()
    if sha != SHA_V1:
        raise SystemExit(f"src/extrair.py mudou (sha256 {sha}); a v1 congelada é {SHA_V1}. Não corro.")
    saida = a.pasta / ("entidades_ensaio" if a.amostra else "entidades")
    saida.mkdir(parents=True, exist_ok=True)
    d = carregar(a.recolha, a.split, a.amostra)
    print(f"{len(d)} notícias; extrator v1 sha256 {sha[:16]}…; {a.processos} processos", flush=True)
    ext = extrair_todas(d, a.processos)
    pd.DataFrame([{"url": u, "fonte": f, "tipo": t, **{k: "; ".join(v) for k, v in ext[u].items()}}
                  for u, f, t in zip(d["url"], d["fonte"], d["tipo"])]).to_csv(saida / "extracoes.csv", index=False)
    ag, cob = agregar(d, ext)
    ag.to_csv(saida / "agregado.csv", index=False)
    cob.to_csv(saida / "cobertura.csv", index=False)
    (saida / "resumo.md").write_text(resumo_md(ag, cob, d, len(ext)), encoding="utf-8")
    print(f"gravado em {saida}", flush=True)


if __name__ == "__main__":
    main()
