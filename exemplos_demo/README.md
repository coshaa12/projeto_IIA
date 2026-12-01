# Textos de exemplo para a demonstração

Todos escritos por nós para a demonstração (não são notícias reais).

- `legislativas_claro.txt` — no âmbito, um só tipo de eleição.
- `fora_do_ambito_economia.txt` — não é sobre eleições: o sistema tem de o dizer.
- `orcamento_com_autarquicas.txt` — fala de orçamento e só menciona as autárquicas de passagem (categoria 2 da análise de falhas).
- `varios_tipos.txt` — mistura legislativas e europeias (categoria 5).

Uso: `python -m src.demo --ficheiro exemplos_demo/legislativas_claro.txt`

## O que se espera ver (verificado em 2026-12-01)
- `legislativas_claro`: no âmbito, regra e modelo dizem legislativas, partidos e candidatos certos.
- `fora_do_ambito_economia`: o sistema diz FORA DO ÂMBITO. (O modelo responde "legislativas" na mesma, por ser a classe maioritária: é por isso que o âmbito vem primeiro.)
- `varios_tipos`: alerta de ambiguidade (margem do modelo de 0,04 entre legislativas e europeias).
- `orcamento_com_autarquicas`: **falha do sistema**. O texto é sobre o orçamento e só menciona as autárquicas de passagem, mas regra e modelo dizem "autárquicas" e não há alerta. É a categoria 2 da análise de falhas, e o sistema não a deteta.
- `--falha 39` (e 7, 23…): reproduz um caso do T9; mostra a previsão fora da dobra, que é a falha real.
- A demo também aceita `--similares [K]` (pesquisa semântica nas notícias do desenvolvimento; ~11 s contra ~5 s sem a opção).
