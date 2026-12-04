#!/usr/bin/env bash
# Build the PDF of the technical report from its LaTeX source.
#
#   scripts/build-paper.sh            # target/paper/neoteny.pdf, copied to web/public/paper/
#   scripts/build-paper.sh --arxiv    # the same, and target/paper/neoteny-arxiv.tar.gz
#
# The source is paper/neoteny.tex, with paper/references.bib, the figures paper/figure-*.tex and
# their shared palette and TikZ styles, paper/style.tex.
# The data figures (figure-fold, figure-frontier, figure-verdicts, figure-eviction) are written
# first by scripts/paper_figures.py from the repository's documents and data; the others are drawn
# by hand. Tectonic (https://tectonic-typesetting.github.io) compiles the report and runs BibTeX
# itself. The PDF is copied to web/public/paper/neoteny-technical-report.pdf, which the Pages site
# serves at https://maxgfr.github.io/neoteny/paper/neoteny-technical-report.pdf.
#
# --arxiv also packs what arXiv needs to compile the report with pdfLaTeX: the .tex, the .bib, the
# .bbl that BibTeX wrote (arXiv does not run BibTeX), the figures, each in its own file, and the
# style file they share.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/target/paper"
NAME="neoteny"
SRC_DIR="$ROOT/paper"
PDF="$ROOT/web/public/paper/neoteny-technical-report.pdf"

arxiv=0
for arg in "$@"; do
  case "$arg" in
    --arxiv) arxiv=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg (expected --arxiv)" >&2; exit 2 ;;
  esac
done

if ! command -v tectonic >/dev/null 2>&1; then
  echo "tectonic not found: install it (brew install tectonic, or see its site)" >&2
  exit 1
fi

python3 -I "$ROOT/scripts/paper_figures.py"

mkdir -p "$OUT" "$(dirname "$PDF")"
# The same source gives the same PDF: its dates are those of the last commit of the source.
if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
  SOURCE_DATE_EPOCH="$(git -C "$ROOT" log -1 --format=%ct -- paper 2>/dev/null || true)"
  export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(date +%s)}"
fi
tectonic --keep-intermediates --keep-logs --outdir "$OUT" "$SRC_DIR/$NAME.tex"

# Fail on what a reader would see as a defect: an undefined reference or citation, a missing
# glyph, or a line that runs into the margin by more than 10pt.
log="$OUT/$NAME.log"
if grep -E "undefined|Missing character" "$log" >/dev/null; then
  grep -E "undefined|Missing character" "$log" >&2
  echo "the log of $log reports undefined references or missing characters" >&2
  exit 1
fi
wide="$(grep -E '^Overfull \\hbox \(([1-9][0-9]+(\.[0-9]+)?)pt too wide' "$log" || true)"
if [ -n "$wide" ]; then
  echo "$wide" >&2
  echo "lines wider than the text by more than 10pt, see $log" >&2
  exit 1
fi

cp "$OUT/$NAME.pdf" "$PDF"
echo "wrote ${PDF#"$ROOT"/}"

if [ "$arxiv" -eq 1 ]; then
  stage="$OUT/arxiv-$NAME"
  rm -rf "$stage"
  mkdir -p "$stage"
  figures=()
  for f in "$SRC_DIR"/figure-*.tex; do
    cp "$f" "$stage/"
    figures+=("$(basename "$f")")
  done
  cp "$SRC_DIR/$NAME.tex" "$SRC_DIR/references.bib" "$SRC_DIR/style.tex" "$OUT/$NAME.bbl" "$stage/"
  tar -czf "$OUT/$NAME-arxiv.tar.gz" -C "$stage" "$NAME.tex" "$NAME.bbl" references.bib style.tex "${figures[@]}"
  echo "wrote ${OUT#"$ROOT"/}/$NAME-arxiv.tar.gz"
fi
