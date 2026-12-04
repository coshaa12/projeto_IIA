# Cobertura das eleições portuguesas no Arquivo.pt, 2015–2024

Text Mining sobre 21 143 notícias de seis órgãos de comunicação social (Público, Expresso, Observador, Diário de Notícias, Jornal de Notícias e RTP).
Introdução à Inteligência Artificial, Mestrado em IA, Universidade do Minho. Grupo 09, opção 10.

O artigo está em `relatorio/main.pdf`.

## Instalação

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download pt_core_news_sm
```

Todos os comandos correm na raiz do repositório.

## Reproduzir a tabela principal

```bash
python -m src.reproduzir_tabela
```

Recalcula a tabela de classificação no teste a partir de `resultados/teste_a/predicoes.csv`, sem treinar nada, e escreve em `data/teste_a/`. O teste foi aberto uma só vez; este comando não o reabre.

## Demonstração

```bash
python -m src.demo --ficheiro exemplos_demo/legislativas_claro.txt
```

Também aceita `--texto`, `--url`, `--falha N` e `--similares K`. Precisa do modelo congelado `data/teste_a/modelos/M2.joblib`, que não está no repositório. O que cada exemplo deve mostrar está em `exemplos_demo/README.md`.

## Painel

`painel/painel.html` abre-se no browser, sem servidor nem internet. Para o regenerar: `python -m src.painel`.

## Pipeline completo

Cada passo lê o que o anterior gravou em `data/`.

| Passo | Comando | Saída |
|---|---|---|
| Viabilidade (opcional) | `python -m src.sondagem`, `python -m src.validar_html` | `data/sondagem/` |
| Recolha | `python -m src.pesquisa`, `python -m src.descarregar` | `data/recolha/` |
| Filtro de âmbito e tipo | `python -m src.filtro` | `data/recolha/corpus.csv` |
| Divisão desenvolvimento/teste | `python -m src.split` | `data/split/split.csv` |
| Caracterização | `python -m src.caracterizar` | `data/caracterizacao/` |
| Pré-processamento | `python -m src.preprocessar --lemas`, `python -m src.preprocessar` | `data/preprocessamento/` |
| Embeddings | `python -m src.embeddings --variante normal`, `--variante mascara` | `data/embeddings/` |
| Classificação (validação cruzada) | `python -m src.classificar` | `data/classificacao*/` |
| Teste | `python -m src.teste_a congelar`, `avaliar --abrir-teste …`, `medir` | `data/teste_a/` |
| Grupos | `python -m src.agrupar --grelha`, `--descrever …`, `python -m src.estabilidade_k`, `python -m src.ic_grupos` | `data/agrupamento_limpo/` |
| Picos | `python -m src.picos` | `data/picos/` |
| Extração e entidades | `python -m src.avaliar_extracao`, `python -m src.entidades` | `data/extracao/` |
| Análise de falhas | `python -m src.analise_erros`, `python -m src.analisa_t9_revisao` | `data/analise_erros/` |
| Custo computacional | `python -m src.custo` | `data/custo/` |

A pesquisa demora cerca de 2,5 h e a descarga várias horas. Ambas se retomam com o mesmo comando depois de um Ctrl+C, mas não devem correr ao mesmo tempo, porque partilham o limite de pedidos da API.

## Fora do repositório

- **Textos e HTML das notícias:** os termos do Arquivo.pt proíbem a redistribuição. Reconstroem-se com a recolha, mas o arquivo pode ter mudado entretanto.
- **Anotações do grupo e modelos congelados:** sem eles não se reabre o teste, mas a tabela reproduz-se com `src.reproduzir_tabela`.

Os scripts de `src/` não devem mudar de sítio nem de conteúdo: o manifesto do teste guarda o `sha256` de vários deles.
