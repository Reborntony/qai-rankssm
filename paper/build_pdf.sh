#!/usr/bin/env bash
# Reproducible arXiv PDF build script for XTAI-FM V3 (WSL Ubuntu TeX Live).
# Compiles BOTH main_anonymous.pdf and main_named.pdf with strict zero-undefined checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

build_one() {
    local target="$1"
    echo "=== Building ${target}.pdf ==="
    rm -f "${target}.aux" "${target}.bbl" "${target}.blg" "${target}.log" "${target}.out"
    pdflatex -interaction=nonstopmode -halt-on-error "${target}.tex" > "${target}_pass1.log"
    bibtex "${target}" > "${target}_bibtex.log"
    pdflatex -interaction=nonstopmode -halt-on-error "${target}.tex" > "${target}_pass2.log"
    pdflatex -interaction=nonstopmode -halt-on-error "${target}.tex" > "${target}_pass3.log"

    if grep -E "LaTeX Warning: (Reference|Citation) .* undefined|There were undefined references|There were undefined citations" "${target}.log"; then
        echo "ERROR: Undefined references or citations found in ${target}.log!" >&2
        exit 1
    fi
    if grep -E "Warning--I didn't find a database entry" "${target}.blg"; then
        echo "ERROR: Missing BibTeX entry in ${target}.blg!" >&2
        exit 1
    fi
    local overfull
    overfull="$(grep -c "Overfull \\\\hbox" "${target}.log" || true)"
    rm -f "${target}_pass1.log" "${target}_pass2.log" "${target}_pass3.log" "${target}_bibtex.log"
    echo "SUCCESS: ${target}.pdf built cleanly (overfull hbox count: ${overfull})."
}

build_one "main_anonymous"
build_one "main_named"
echo "=== ALL ARXIV PDFs BUILT SUCCESSFULLY ==="
ls -lh main_anonymous.pdf main_named.pdf
