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

## Reproduzir a tabela principal do artigo (um comando)

```bash
python -m src.reproduzir_tabela
```

Recalcula, em segundos e sem treinar nada, a tabela de classificação no teste do artigo (F1-macro e exatidão dos 7 modelos com IC95 por *bootstrap*, F1 por classe, matrizes de confusão e comparações com McNemar exato e Holm). Lê só `resultados/teste_a/predicoes.csv` (URL, grupo, rótulo e previsão de cada modelo; sem texto) e escreve em `data/teste_a/` (cria a pasta). Se aí já existir um `predicoes.csv` diferente, recusa-se a sobrepor.

- Versões fixadas em `requirements.txt` (Python 3.14); semente 42 (bootstrap com 2 000 repetições, modelos e amostragens).
- O conjunto de teste foi aberto **uma só vez** (protocolo em `src/teste_a.py`, com trava `data/teste_aberto.lock`). O comando acima não o reabre: repete as contas sobre as previsões então gravadas.
- Verificado em 2026-12-01 numa cópia só com `src/` e `resultados/`: os 5 ficheiros de resultados saem idênticos, byte a byte, aos do artigo.

## Demonstração sobre um documento novo

```bash
python -m src.demo --ficheiro exemplos_demo/legislativas_claro.txt   # ou --texto "…", --url https://…, --falha 39
```

Aplica o pipeline a um texto: se está no âmbito (eleições portuguesas), tipo de eleição (regra de palavras-chave e SVM congelado), partidos e candidatos (extrator v1) e alertas (fora do âmbito, tipos ambíguos, regra e modelo em desacordo). `--falha N` repete um dos 51 casos da análise de falhas. `--similares [K]` acrescenta, no fim, as K notícias do desenvolvimento mais parecidas (pesquisa semântica com as mesmas *embeddings* do projeto; carrega o modelo MiniLM, por isso a demonstração passa de ~5 s para ~11 s; sem a opção, não se carrega). Os textos de `exemplos_demo/` são nossos (ver o README dessa pasta, que diz o que se espera ver, incluindo uma falha).
Precisa de `data/teste_a/modelos/M2.joblib` (modelo congelado, 22 MB, fora do repositório) e do modelo spaCy `pt_core_news_sm`.

## Painel de resultados (extra)

`painel/painel.html` abre-se com duplo clique, sem servidor nem rede (um só ficheiro, sem bibliotecas). Mostra a cronologia semanal com os picos e as janelas das eleições, os grupos temáticos por jornal com intervalos de confiança, a classificação no teste (F1-macro e matriz de confusão), os partidos e candidatos mais mencionados e a análise de falhas. O filtro "Tipo de eleição" no topo muda a cronologia, a matriz e as entidades; passe o rato (ou use as setas do teclado na cronologia) para ler cada valor. Tem tema claro e escuro.

Para o regenerar a partir dos resultados em `data/`: `python -m src.painel` (o desenho está em `src/painel_modelo.html`). Só leva números agregados e os títulos dos picos da série total.

## Pipeline completo, por ordem

Cada passo lê o que o anterior gravou em `data/` (fora do Git). Todos se correm na raiz, como módulo.

| Passo | Comando | Saída principal |
|---|---|---|
| Recolha | `python -m src.pesquisa`, `python -m src.descarregar` (ver acima) | `data/recolha/` |
| Filtro de âmbito e tipo | `python -m src.filtro` | `data/recolha/corpus.csv` |
| Divisão desenvolvimento/teste | `python -m src.split` | `data/split/split.csv` |
| Caracterização (Zipf, comprimentos) | `python -m src.caracterizar` | `data/caracterizacao/` |
| Pré-processamento (estudo) | `python -m src.preprocessar --lemas`, depois `python -m src.preprocessar` | `data/preprocessamento/` |
| Embeddings | `python -m src.embeddings --variante normal`, `--variante mascara` | `data/embeddings/` |
| Classificação no desenvolvimento (CV) | `python -m src.classificar` | `data/classificacao*/` |
| Teste (uma só vez) | `python -m src.teste_a congelar`, `avaliar --abrir-teste …`, `medir` | `data/teste_a/` |
| Grupos (k-médias, NMF) | `python -m src.agrupar --grelha`, `--descrever …`, `python -m src.estabilidade_k`, `python -m src.ic_grupos` | `data/agrupamento_limpo/` |
| Picos de cobertura | `python -m src.picos` | `data/picos/` |
| Extração (T8) e entidades | `python -m src.avaliar_extracao`, `python -m src.entidades` | `data/extracao/` |
| Análise de falhas (T9) | `python -m src.analise_erros`, depois `python -m src.analisa_t9_revisao` (lê `resultados/t9/`) | `data/analise_erros/` |
| Custo computacional | `python -m src.custo` | `data/custo/` |

## O que não está no repositório, e porquê

- **Textos e HTML das notícias:** os termos do Arquivo.pt proíbem a redistribuição. Reconstroem-se com `src.pesquisa` e `src.descarregar` (cerca de 2,5 h de pesquisa e várias horas de descarga). O arquivo pode mudar, por isso um corpus reconstruído pode diferir ligeiramente do usado no artigo.
- **Anotações do grupo** (filtro, extração, revisão do T9) e **modelos congelados**: ficam fora do Git. O protocolo do teste (`congelar` e `avaliar`) precisa do corpus congelado e dessas anotações, pelo que um leitor externo repete as contas sobre as previsões (comando acima), mas não reabre o teste.

## Mapa de `src/`: o que é pipeline do projeto e o que são ferramentas do grupo

**A. Pipeline (produz números, tabelas ou figuras do artigo)**
`arquivo`, `fontes`, `pesquisa`, `descarregar`, `noticia` (recolha) · `filtro`, `split`, `lixo_pagina` (âmbito, rótulo, divisão, limpeza) · `caracterizar` (T1) · `preprocessar` (T4) · `embeddings` (T5) · `classificar`, `grelha_estendida`, `subconjunto_dificil`, `teste_a` (T6) · `agrupar`, `estabilidade_k`, `ic_grupos`, `figura_grupos` (T7) · `extrair`, `extrair_v2`, `avaliar_extracao`, `avaliar_extracao_v2`, `entidades`, `picos` (T8, T8b) · `analise_erros` (T9) · `custo` (T10) · `sondagem`, `validar_html` (fase 0, viabilidade).

**B. Avaliação do filtro e do extrator com anotação humana (os números do artigo dependem delas, mas o trabalho é do grupo)**
`revisao`, `segunda_opiniao`, `terceira_opiniao` (geram as folhas de anotação às cegas) · `resolver_opinioes`, `comparar_segunda`, `verdade` (juntam as opiniões e medem a concordância) · `avaliar_filtro`, `avaliar_filtro_final`, `modelo_vs_humanos`, `avaliar_sem_tipo` (medem o filtro e o modelo contra as anotações) · `anotacao_t8` (amostra de anotação do extrator).

**C. Ferramentas só do grupo (logística; nada do artigo depende de as correr)**
`analisa_t9_revisao` (conta a concordância; é aqui que nasce o kappa do artigo, e lê `resultados/t9/`).

**D. Entrega e apresentação**
`reproduzir_tabela` (comando único), `demo`, `painel` (com `painel_modelo.html`), `empacotar` (zip) · `exemplos_demo/`, `painel/` e `resultados/`.

Os scripts de A e de B têm de ficar onde estão: o manifesto do teste guarda o `sha256` de vários (`filtro`, `classificar`, `preprocessar`, `teste_a`…), e mudá-los de pasta ou de conteúdo quebra a verificação.
