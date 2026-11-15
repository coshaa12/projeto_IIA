"""T8: avaliação da v2 do extrator (D048), POSTERIOR AOS DADOS (otimista). Não altera o avaliador de 2026-11-15
nem a v1: põe src/extrair_v2.py no lugar de `src.extrair` e chama o `main` do avaliador, com --v2 e saída própria.

Uso:  python -m src.avaliar_extracao_v2        (110 notícias; saída em data/extracao/avaliacao_v2/)
"""

import hashlib
import sys
from pathlib import Path

import src.extrair_v2 as v2

sys.modules["src.extrair"] = v2  # antes de importar o avaliador (que faz `from src.extrair import PARTIDOS`)

import src.avaliar_extracao as A  # noqa: E402

SAIDA = Path("data/extracao/avaliacao_v2")

if __name__ == "__main__":
    sha_v2 = hashlib.sha256(Path("src/extrair_v2.py").read_bytes()).hexdigest()
    sha_v1 = hashlib.sha256(Path("src/extrair.py").read_bytes()).hexdigest()
    print(f"extrator v2: src/extrair_v2.py sha256 {sha_v2}")
    print(f"v1 (src/extrair.py) sha256 {sha_v1}  (v1 congelada: {A.SHA_V1})")
    if sha_v1 != A.SHA_V1:
        raise SystemExit("src/extrair.py (v1) já não é a congelada: não corro.")
    A.SHA_V1 = sha_v2  # só para o rótulo do avaliador sair "extrator v2, posterior aos dados"
    SAIDA.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--v2", "--saida", str(SAIDA)]
    A.main()
