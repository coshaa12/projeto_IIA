"""T8: avaliação da extração de partidos e candidatos (protocolo D044, fixado antes de ver resultados).

Modo real (por omissão): extrator congelado (src/extrair.py v1; o script recusa outro sha256 sem --v2) sobre o texto
que os anotadores viram (coluna `texto` de data/extracao/anotacao_t8_<nome>.csv, já cortada às 1 200 palavras), contra
data/extracao/anotacao_t8_<nome>_feito.csv dos anotadores que entregaram. Se faltar algum, o resultado sai PRELIMINAR.

Modo --sintetico: NÃO lê nenhum ficheiro _feito. Corre o extrator nas 30 notícias de desenvolvimento
(data/extracao/desenvolvimento.csv), fabrica três "anotadores" a partir da própria extração com erros inseridos de
propósito (omissões, acrescentos, sinónimos de siglas, nomes abreviados) e corre a avaliação inteira sobre eles; antes,
verifica as regras de correspondência com exemplos da D044. Serve só para ver se o código corre e faz o que deve.

Medidas (D044): partidos e candidatos separados; métodos partidos_dic, partidos_spacy, cand_contexto, cand_figuras e
cand_uniao; candidatos em três níveis (exato, principal, permissivo); micro (IC95 de Wilson e bootstrap de notícias) e
macro; por tipo de eleição; concordância por pares nas notícias comuns.

Saídas: data/extracao/avaliacao/ (real) ou data/extracao/teste_sintetico/ (sintético): resultado.md, metricas.csv,
concordancia.csv, previsoes.csv, verdade.csv.

Uso:
    python -m src.avaliar_extracao --sintetico
    python -m src.avaliar_extracao
"""

import argparse
import hashlib
import math
import re
import unicodedata
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.extrair import PARTIDOS

SHA_V1 = "2d70764c119d38fb67badaec3f9ac202195cdca624f1885aeb9f00ccb570258f"  # D044: extrator congelado
ANOTADORES = ["david", "diogo", "goncalo", "joao"]
MAX_PALAVRAS = 1200
Z = 1.959964
SEMENTE = 42
N_BOOT = 2000
PARTICULAS = {"de", "da", "do", "das", "dos", "e"}
NIVEIS = ["exato", "principal", "permissivo"]
COBERTOS = set(PARTIDOS)  # D044: partidos que o dicionário do extrator cobre (medida secundária)
METODOS = {"partidos": ["partidos_dic", "partidos_spacy"], "candidatos": ["cand_contexto", "cand_figuras", "cand_uniao"]}


# --- normalização -----------------------------------------------------------------------------------------------
def sem_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm(s):
    s = sem_acentos(str(s)).lower()
    s = re.sub(r"\s*/\s*", "-", s)
    s = re.sub(r"[^\w\s-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


SINONIMOS = {  # D044 (fixado antes de ver resultados)
    "cds": "CDS-PP", "cds-pp": "CDS-PP", "cds pp": "CDS-PP",
    "ppd-psd": "PSD", "ppd psd": "PSD", "psd": "PSD",
    "bloco": "BE", "bloco de esquerda": "BE", "be": "BE",
    "ch": "Chega", "chega": "Chega",
    "iniciativa liberal": "IL", "il": "IL",
    "partido socialista": "PS", "ps": "PS",
    "partido comunista portugues": "PCP", "pcp": "PCP",
    "os verdes": "PEV", "pev": "PEV",
    "l": "Livre", "livre": "Livre",
}
CANON = {norm(k): k for k in list(PARTIDOS) + ["NC"]}
CANON.update(SINONIMOS)


def partido(s):
    n = norm(s)
    return CANON.get(n, n)


def lista(celula):
    return [x.strip() for x in str(celula or "").split(";") if x.strip()]


def tokens(nome):
    return [t for t in norm(nome).split() if t not in PARTICULAS]


# --- correspondência de candidatos (D044) ---------------------------------------------------------------------------
def subsequencia(curto, longo):
    it = iter(longo)
    return all(t in it for t in curto)


def corresponde(e, g, outros, nivel):
    """outros: os restantes nomes da notícia (verdade e extração), sem e nem g."""
    if norm(e) == norm(g):
        return True
    if nivel == "exato":
        return False
    te, tg = tokens(e), tokens(g)
    if not te or not tg:
        return False
    curto, longo = sorted([te, tg], key=len)
    if len(curto) < len(longo) or curto == longo:
        apelido = longo[-1]
        if (curto == longo or (subsequencia(curto, longo) and apelido in curto)) and \
                not any(tokens(o) and tokens(o)[-1] == apelido for o in outros):
            return True
    if nivel == "permissivo" and len(curto) == 1 and len(longo) > 1 and curto[0] == longo[0]:
        if not any(tokens(o) and tokens(o)[0] == curto[0] for o in outros):
            return True
    return False


def emparelhar_cand(verdade, prev, nivel):
    """Número de pares (um para um): exatos primeiro, depois a regra principal, depois o primeiro nome."""
    verdade, prev = list(dict.fromkeys(verdade)), list(dict.fromkeys(prev))
    livres_v, livres_p = list(range(len(verdade))), list(range(len(prev)))
    pares = 0
    for etapa in NIVEIS[:NIVEIS.index(nivel) + 1]:
        for i in list(livres_v):
            for j in list(livres_p):
                outros = [x for k, x in enumerate(verdade) if k != i] + [x for k, x in enumerate(prev) if k != j]
                if corresponde(prev[j], verdade[i], outros, etapa):
                    pares += 1
                    livres_v.remove(i)
                    livres_p.remove(j)
                    break
    return pares, len(verdade), len(prev)


def emparelhar_part(verdade, prev):
    v, p = {partido(x) for x in verdade}, {partido(x) for x in prev}
    return len(v & p), len(v), len(p)


def filtrar(verdade, verd):
    return verdade if verd == "toda" else [x for x in verdade if partido(x) in COBERTOS]


def contar(tarefa, verdade, prev, nivel="principal"):
    return emparelhar_part(verdade, prev) if tarefa == "partidos" else emparelhar_cand(verdade, prev, nivel)


# --- verdade das notícias comuns: mais de metade dos anotadores ----------------------------------------------------
def verdade_maioria(tarefa, listas):
    n = len(listas)
    if tarefa == "partidos":
        conta = {}
        for l in listas:
            for x in {partido(y) for y in l}:
                conta[x] = conta.get(x, 0) + 1
        return sorted(x for x, c in conta.items() if c > n / 2)
    grupos = []  # cada grupo: [nomes], {anotadores}
    for a, l in enumerate(listas):
        for nome in dict.fromkeys(l):
            for g in grupos:
                if a not in g[1] and any(corresponde(nome, m, [], "principal") for m in g[0]):
                    g[0].append(nome)
                    g[1].add(a)
                    break
            else:
                grupos.append([[nome], {a}])
    return [max(g[0], key=lambda s: len(tokens(s))) for g in grupos if len(g[1]) > n / 2]


# --- estatística ---------------------------------------------------------------------------------------------------
def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    m = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - m, c + m


def metricas(contagens, rng):
    """contagens: array (n_noticias, 3) com VP, |verdade|, |previsão|."""
    c = np.asarray(contagens, dtype=float)
    vp, nv, npv = c.sum(axis=0)
    prec, rev = (vp / npv if npv else float("nan")), (vp / nv if nv else float("nan"))
    f1 = 2 * vp / (nv + npv) if nv + npv else float("nan")
    boot = []
    for _ in range(N_BOOT):
        s = c[rng.integers(0, len(c), len(c))].sum(axis=0)
        boot.append((s[0] / s[2] if s[2] else np.nan, s[0] / s[1] if s[1] else np.nan))
    boot = np.array(boot)
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)  # réplicas sem previsões num tipo pequeno
    com_p, com_v = c[c[:, 2] > 0], c[c[:, 1] > 0]
    return {"n_noticias": len(c), "sem_verdade_nem_previsao": int(((c[:, 1] == 0) & (c[:, 2] == 0)).sum()),
            "vp": int(vp), "n_verdade": int(nv), "n_previsao": int(npv),
            "precisao": prec, "precisao_wilson": wilson(int(vp), int(npv)),
            "precisao_boot": tuple(np.nanpercentile(boot[:, 0], [2.5, 97.5])),
            "revocacao": rev, "revocacao_wilson": wilson(int(vp), int(nv)),
            "revocacao_boot": tuple(np.nanpercentile(boot[:, 1], [2.5, 97.5])), "f1": f1,
            "precisao_macro": float(np.mean(com_p[:, 0] / com_p[:, 2])) if len(com_p) else float("nan"),
            "revocacao_macro": float(np.mean(com_v[:, 0] / com_v[:, 1])) if len(com_v) else float("nan")}


# --- extração --------------------------------------------------------------------------------------------------------
def cortar(texto):
    return " ".join(str(texto or "").split()[:MAX_PALAVRAS])


def correr_extrator(textos):
    import spacy
    from src.extrair import extrair
    nlp = spacy.load("pt_core_news_sm", disable=["lemmatizer"])
    out = {}
    for i, t in textos.items():
        x = extrair(t, nlp)
        x["cand_uniao"] = list(dict.fromkeys(x["cand_contexto"] + x["cand_figuras"]))
        out[i] = x
    return out


# --- avaliação -------------------------------------------------------------------------------------------------------
def avaliar(info, verdade, prev, anot_comuns, saida, rotulo):
    """info: DataFrame (id, tipo, subgrupo); verdade: {id: {tarefa: lista}}; prev: {id: {metodo: lista}};
    anot_comuns: {id: {anotador: {tarefa: lista}}} para a concordância."""
    rng = np.random.default_rng(SEMENTE)
    linhas = []
    for tarefa, metodos in METODOS.items():
        niveis = ["-"] if tarefa == "partidos" else NIVEIS
        for metodo in metodos:
            for nivel in niveis:
                for verd in (["toda", "cobertos"] if tarefa == "partidos" else ["toda"]):
                    for tipo, ids in [("todos", list(info["id"]))] + [(t, list(g["id"])) for t, g in info.groupby("tipo")]:
                        cont = [contar(tarefa, filtrar(verdade[i][tarefa], verd), prev[i][metodo],
                                       nivel if nivel != "-" else "principal") for i in ids]
                        m = metricas(cont, rng)
                        linhas.append({"tarefa": tarefa, "metodo": metodo, "nivel": nivel, "verdade": verd, "tipo": tipo, **m})
    met = pd.DataFrame(linhas)

    # por anotador, nas notícias individuais (D044): partidos com a verdade toda; candidatos ao nível principal
    por_anot = []
    ind = info[info["subgrupo"] == "individual"]
    for a, g in ind.groupby("anotador"):
        ids = list(g["id"])
        vazias = sum(1 for i in ids if not verdade[i]["partidos"] and not verdade[i]["candidatos"])
        for tarefa, metodos in METODOS.items():
            for metodo in metodos:
                m = metricas([contar(tarefa, verdade[i][tarefa], prev[i][metodo]) for i in ids], rng)
                por_anot.append({"anotador": a, "n_noticias": len(ids), "linhas_vazias": vazias, "tarefa": tarefa,
                                 "metodo": metodo, "n_verdade": m["n_verdade"], "n_previsao": m["n_previsao"], "vp": m["vp"],
                                 "precisao": m["precisao"], "revocacao": m["revocacao"], "f1": m["f1"]})
    por_anot = pd.DataFrame(por_anot)

    conc = []
    for tarefa in METODOS:
        nomes = sorted({a for d in anot_comuns.values() for a in d})
        for a, b in combinations(nomes, 2):
            ids = [i for i, d in anot_comuns.items() if a in d and b in d]
            cont = [contar(tarefa, anot_comuns[i][a][tarefa], anot_comuns[i][b][tarefa]) for i in ids]
            c = np.array(cont, dtype=float).reshape(-1, 3)
            por = [2 * x[0] / (x[1] + x[2]) for x in c if x[1] + x[2] > 0]
            conc.append({"tarefa": tarefa, "par": f"{a}-{b}", "n_noticias": len(ids),
                         "f1_micro": 2 * c[:, 0].sum() / (c[:, 1].sum() + c[:, 2].sum()) if c[:, 1:].sum() else float("nan"),
                         "f1_media_por_noticia": float(np.mean(por)) if por else float("nan"),
                         "ambos_vazios": int(sum(1 for x in c if x[1] + x[2] == 0))})
    conc = pd.DataFrame(conc)

    saida.mkdir(parents=True, exist_ok=True)
    met.round(4).to_csv(saida / "metricas.csv", index=False)
    por_anot.round(4).to_csv(saida / "por_anotador.csv", index=False)
    conc.round(4).to_csv(saida / "concordancia.csv", index=False)
    f = lambda x: f"{x:.3f}" if isinstance(x, float) and not math.isnan(x) else "-"
    fi = lambda t: f"{t[0]:.3f}-{t[1]:.3f}" if not any(math.isnan(v) for v in t) else "-"
    md = [f"# Avaliação da extração (T8, D044) — {rotulo}", "",
          f"Notícias: {len(info)} ({(info['subgrupo'] == 'comum').sum()} comuns). Candidatos ao nível principal salvo indicação.", "",
          "Partidos: verdade 'toda' = medida principal (partidos fora do dicionário contam como omissões); 'cobertos' = só os "
          f"{len(COBERTOS)} partidos do dicionário (secundária).", "",
          "| tarefa | método | nível | verdade | VP | n verdade | n previsão | precisão | Wilson | bootstrap | revocação | Wilson | bootstrap | F1 | P macro | R macro |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in met[met["tipo"] == "todos"].itertuples():
        md.append(f"| {r.tarefa} | {r.metodo} | {r.nivel} | {r.verdade} | {r.vp} | {r.n_verdade} | {r.n_previsao} | {f(r.precisao)} | "
                  f"{fi(r.precisao_wilson)} | {fi(r.precisao_boot)} | {f(r.revocacao)} | {fi(r.revocacao_wilson)} | "
                  f"{fi(r.revocacao_boot)} | {f(r.f1)} | {f(r.precisao_macro)} | {f(r.revocacao_macro)} |")
    md += ["", "Por tipo de eleição (partidos_dic; cand_uniao ao nível principal): precisão / revocação / F1", "",
           "| tipo | partidos | candidatos |", "|---|---|---|"]
    for t in sorted(info["tipo"].unique()):
        p = met[(met.metodo == "partidos_dic") & (met.verdade == "toda") & (met.tipo == t)].iloc[0]
        c = met[(met.metodo == "cand_uniao") & (met.nivel == "principal") & (met.tipo == t)].iloc[0]
        md.append(f"| {t} | {f(p.precisao)} / {f(p.revocacao)} / {f(p.f1)} | {f(c.precisao)} / {f(c.revocacao)} / {f(c.f1)} |")
    md += ["", "Por anotador, nas notícias individuais (partidos com a verdade toda; candidatos ao nível principal):", "",
           "| anotador | notícias | linhas vazias | tarefa | método | n verdade | n previsão | precisão | revocação | F1 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.anotador} | {r.n_noticias} | {r.linhas_vazias} | {r.tarefa} | {r.metodo} | {r.n_verdade} | {r.n_previsao} | "
           f"{f(r.precisao)} | {f(r.revocacao)} | {f(r.f1)} |" for r in por_anot.itertuples()]
    md += ["", "Concordância entre anotadores nas notícias comuns (F1 entre as listas; candidatos ao nível principal):", "",
           "| tarefa | par | notícias | F1 micro | F1 médio por notícia | ambos vazios |", "|---|---|---|---|---|---|"]
    md += [f"| {r.tarefa} | {r.par} | {r.n_noticias} | {f(r.f1_micro)} | {f(r.f1_media_por_noticia)} | {r.ambos_vazios} |"
           for r in conc.itertuples()]
    (saida / "resultado.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return met, conc, por_anot


# --- modo sintético --------------------------------------------------------------------------------------------------
def testes_regras():
    assert corresponde("Rebelo de Sousa", "Marcelo Rebelo de Sousa", [], "principal")
    assert not corresponde("Marcelo", "Marcelo Rebelo de Sousa", [], "principal")
    assert corresponde("Marcelo", "Marcelo Rebelo de Sousa", [], "permissivo")
    assert not corresponde("Marcelo", "Marcelo Rebelo de Sousa", ["Marcelo Caetano"], "permissivo")
    assert corresponde("Costa", "António Costa", [], "principal")
    assert not corresponde("Costa", "António Costa", ["Assunção Cristas", "Isabel Costa"], "principal")
    assert not corresponde("Pedro Nuno", "Pedro Nuno Santos", [], "principal")  # limite declarado na D044
    assert corresponde("ANTÓNIO COSTA", "António Costa", [], "exato")
    assert not corresponde("Costa", "António Costa", [], "exato")
    assert partido("Bloco de Esquerda") == "BE" and partido("CDS") == "CDS-PP" and partido("PPD/PSD") == "PSD"
    assert filtrar(["PS", "JPP", "Bloco"], "cobertos") == ["PS", "Bloco"] and filtrar(["NC"], "cobertos") == []
    assert partido("CH") == "Chega" and partido("Aliança") == "Aliança" and partido("CDU") == "CDU" and partido("JPP") == "jpp"
    assert emparelhar_cand(["António Costa", "Rui Rio"], ["Costa", "Rio", "Marcelo"], "principal") == (2, 2, 3)
    assert emparelhar_cand(["António Costa"], ["António Costa", "Costa"], "principal") == (1, 1, 2)
    assert verdade_maioria("partidos", [["PS", "Bloco"], ["PS", "BE"], ["PSD"]]) == ["BE", "PS"]
    assert verdade_maioria("candidatos", [["António Costa"], ["Costa", "Rui Rio"], ["Rui Rio"]]) in (["António Costa", "Rui Rio"], ["Rui Rio", "António Costa"])
    print("regras de correspondência: todos os exemplos da D044 passam")


def perturbar(x, rng):
    sin = {"BE": "Bloco de Esquerda", "CDS-PP": "CDS", "Chega": "CH", "PSD": "PPD/PSD"}
    part = [sin.get(p, p) if rng.random() < 0.3 else p for p in x["partidos_dic"] if rng.random() > 0.15]
    if rng.random() < 0.2:
        part.append(rng.choice(["PAN", "Livre", "JPP", "IL"]))
    cand = []
    for c in x["cand_uniao"]:
        if rng.random() < 0.15:
            continue
        t = c.split()
        u = rng.random()
        cand.append(" ".join(t[1:]) if u < 0.2 and len(t) > 1 else t[0] if u < 0.3 and len(t) > 1 else c)
    if rng.random() < 0.15:
        cand.append("Fulano de Tal Inventado")
    return {"partidos": part, "candidatos": cand}


def sintetico(args):
    testes_regras()
    d = pd.read_csv(args.pasta / "desenvolvimento.csv")
    t = pd.read_json(args.recolha / "noticias.jsonl", lines=True)[["url", "texto"]].drop_duplicates("url")
    d = d.merge(t, on="url", how="left").reset_index(drop=True)
    d["id"] = [f"dev_{i:02d}" for i in range(len(d))]
    prev = correr_extrator(dict(zip(d["id"], d["texto"].map(cortar))))
    rng = np.random.default_rng(SEMENTE)
    falsos = ["s1", "s2", "s3"]
    d["subgrupo"] = ["comum" if i < 10 else "individual" for i in range(len(d))]
    d["anotador"] = ["todos" if i < 10 else falsos[i % 3] for i in range(len(d))]
    verdade, comuns = {}, {}
    for k, i in enumerate(d["id"]):
        if k < 10:
            anots = {a: perturbar(prev[i], rng) for a in falsos}
            comuns[i] = anots
            verdade[i] = {tarefa: verdade_maioria(tarefa, [anots[a][tarefa] for a in falsos]) for tarefa in METODOS}
        else:
            verdade[i] = perturbar(prev[i], rng)
    met, _, _ = avaliar(d[["id", "tipo", "subgrupo", "anotador"]], verdade, prev, comuns, args.saida or args.pasta / "teste_sintetico",
                     "TESTE SINTÉTICO (verdade fabricada a partir do extrator; não é um resultado)")
    # verificações de coerência do teste: a verdade foi fabricada a partir de partidos_dic e cand_uniao
    pd_ = met[(met.metodo == "partidos_dic") & (met.verdade == "toda") & (met.tipo == "todos")].iloc[0]
    pc_ = met[(met.metodo == "partidos_dic") & (met.verdade == "cobertos") & (met.tipo == "todos")].iloc[0]
    assert pc_.revocacao >= pd_.revocacao and abs(pc_.precisao - pd_.precisao) < 1e-9, "medida 'cobertos' incoerente"
    assert pd_.precisao > 0.6 and pd_.revocacao > 0.6, "partidos_dic devia acertar muito numa verdade feita a partir dele"
    cu = met[(met.metodo == "cand_uniao") & (met.tipo == "todos")].set_index("nivel")
    assert cu.loc["exato", "vp"] <= cu.loc["principal", "vp"] <= cu.loc["permissivo", "vp"], "níveis não são cumulativos"
    print("verificações do teste sintético: passam")


# --- modo real -------------------------------------------------------------------------------------------------------
def real(args):
    sha = hashlib.sha256(Path("src/extrair.py").read_bytes()).hexdigest()
    if sha != SHA_V1 and not args.v2:
        raise SystemExit(f"src/extrair.py mudou (sha256 {sha}); a v1 congelada é {SHA_V1}. Use --v2 para uma versão "
                         "posterior aos dados, declarada como tal.")
    chave = pd.read_csv(args.pasta / "anotacao_t8_chave.csv")
    entregues = [n for n in ANOTADORES if (args.pasta / f"anotacao_t8_{n}_feito.csv").exists()]
    faltam = [n for n in ANOTADORES if n not in entregues]
    textos, anot = {}, {}
    for n in entregues:
        modelo = pd.read_csv(args.pasta / f"anotacao_t8_{n}.csv", keep_default_na=False)
        feito = pd.read_csv(args.pasta / f"anotacao_t8_{n}_feito.csv", keep_default_na=False, dtype=str, encoding="utf-8-sig")
        if sorted(modelo["id"]) != sorted(feito["id"]):
            raise SystemExit(f"{n}: os ids do ficheiro feito não coincidem com os do modelo")
        textos.update(dict(zip(modelo["id"], modelo["texto"])))
        for r in feito.itertuples():
            anot.setdefault(r.id, {})[n] = {"partidos": lista(r.partidos), "candidatos": lista(r.candidatos)}
    info = chave[chave["id"].isin(anot)].copy()
    info = info[(info["subgrupo"] == "comum") | info["anotador"].isin(entregues)]
    verdade, comuns = {}, {}
    for r in info.itertuples():
        d = anot[r.id]
        if r.subgrupo == "comum":
            comuns[r.id] = d
            verdade[r.id] = {t: verdade_maioria(t, [d[a][t] for a in d]) for t in METODOS}
        else:
            verdade[r.id] = d[r.anotador]
    prev = correr_extrator({i: textos[i] for i in info["id"]})
    saida = args.saida or args.pasta / "avaliacao"
    rotulo = (f"PRELIMINAR (faltam: {', '.join(faltam)})" if faltam else "completa") + (" — extrator v2, posterior aos dados" if sha != SHA_V1 else " — extrator v1 congelado")
    avaliar(info[["id", "tipo", "subgrupo", "anotador"]], verdade, prev, comuns, saida, rotulo)
    pd.DataFrame([{"id": i, **{k: "; ".join(v) for k, v in prev[i].items()}} for i in info["id"]]).to_csv(saida / "previsoes.csv", index=False)
    pd.DataFrame([{"id": i, **{k: "; ".join(v) for k, v in verdade[i].items()}} for i in info["id"]]).to_csv(saida / "verdade.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sintetico", action="store_true")
    ap.add_argument("--v2", action="store_true", help="aceita um extrator diferente da v1 congelada (declarar como posterior)")
    ap.add_argument("--recolha", type=Path, default=Path("data/recolha"))
    ap.add_argument("--pasta", type=Path, default=Path("data/extracao"))
    ap.add_argument("--saida", type=Path, default=None)
    args = ap.parse_args()
    sintetico(args) if args.sintetico else real(args)


if __name__ == "__main__":
    main()
