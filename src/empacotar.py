"""Monta o ficheiro de entrega TM-GRUPO09-OPCAO10.zip (PDF + fontes LaTeX + código).

    python -m src.empacotar [--destino ../TM-GRUPO09-OPCAO10.zip]

Inclui exatamente o que o Git versionaria (ficheiros seguidos e novos, sem os ignorados): código (src/), README,
requirements, resultados/ e exemplos_demo/, e o artigo (relatorio/: main.tex, main.pdf, referencias.bib, llncs.cls,
splncs04.bst, figuras/). NÃO inclui data/, .venv nem modelos (o enunciado pede só código e um script que os
reconstrua). Usa o estado atual da pasta de trabalho, incluindo alterações ainda sem commit. Exclui o PDF do enunciado.
"""
import argparse
import subprocess
import zipfile
from pathlib import Path

RAIZ_ZIP = "TM-GRUPO09-OPCAO10"
EXCLUIR = {"TM_Enunciado_Trabalho_Grupo.pdf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", default=f"../{RAIZ_ZIP}.zip")
    a = ap.parse_args()
    lista = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    ficheiros = sorted(f for f in lista if f not in EXCLUIR and Path(f).is_file() and "__pycache__" not in f)
    with zipfile.ZipFile(a.destino, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ficheiros:
            z.write(f, f"{RAIZ_ZIP}/{f}")
    tam = Path(a.destino).stat().st_size / 1e6
    print(f"{a.destino}: {len(ficheiros)} ficheiros, {tam:.1f} MB")


if __name__ == "__main__":
    main()
