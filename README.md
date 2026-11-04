# projeto_IIA

Text Mining sobre notícias de eleições (2015–2024) recolhidas no Arquivo.pt.
Introdução à Inteligência Artificial, Mestrado em IA, Universidade do Minho — Grupo 09, Opção 10.

## Instalação

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Estrutura

- `src/` — código do pipeline (scripts reprodutíveis)
- `notebooks/` — exploração e visualização; chamam o código de `src/`
- `data/` — dados gerados pelos scripts (fora do Git)
- `relatorio/` — artigo em LaTeX (Springer LNCS)

## Fase 0: sondagem do Arquivo.pt

Correr na raiz do repositório:

```bash
python -m src.sondagem                 # sondagem completa, ~30-35 minutos
python -m src.sondagem --anos 2019     # teste rápido
```

Os resultados ficam em `data/sondagem/`. Para os explorar, abrir `notebooks/01_sondagem.ipynb`.

Validação da extração a partir do HTML arquivado (usa `data/sondagem/resultados.csv`):

```bash
python -m src.validar_html             # 3 notícias por jornal e ano, ~3 minutos
```

## Fase 2: recolha

```bash
python -m src.pesquisa                    # URLs candidatos, ~2,5 h (retomável)
python -m src.descarregar                 # HTML e extração do texto, várias horas (retomável)
python -m src.descarregar --rejeitadas 200   # amostra de rejeitadas pelo pré-filtro (revocação)
```

Os dois passos podem ser interrompidos (Ctrl+C) e retomados com o mesmo comando. Não devem correr em simultâneo (partilham o limite de pedidos da API). Os resultados ficam em `data/recolha/`.
