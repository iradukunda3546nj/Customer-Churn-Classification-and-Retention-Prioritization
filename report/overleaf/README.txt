Technical report - Overleaf project
===================================

Files
  main.tex           the report (entry point)
  references.bib     bibliography source (IEEE style, cited in order of first use)
  IEEEtran.bst       IEEE bibliography style, v1.14 (from CTAN), included so no download is needed
  figures/           cmu-a.png (title-page logo), fig_eda.pdf, fig_threshold.pdf, fig_confusion.pdf
                     (all referenced by relative path)

Compile on Overleaf
  1. New Project > Upload Project > choose this ZIP.
  2. Menu > Settings: Compiler = pdfLaTeX, Main document = main.tex.
  3. Recompile. Overleaf runs latexmk, which runs BibTeX automatically.
  4. Download the PDF and rename it Report_IRADUKUNDA_cleveri.pdf.

Compile locally (TeX Live or MiKTeX)
  pdflatex main
  bibtex main
  pdflatex main
  pdflatex main
  (or simply: latexmk -pdf main)
  then rename main.pdf to Report_IRADUKUNDA_cleveri.pdf

Packages used: newtxtext/newtxmath (Times), geometry, graphicx, booktabs, caption,
titlesec, xcolor, hyperref, xurl, fontenc, inputenc. All ship with standard TeX Live / Overleaf.
