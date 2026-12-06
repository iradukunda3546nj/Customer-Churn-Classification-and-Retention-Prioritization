r"""Main-text word count for overleaf/main.tex (run: python report/count_words.py).

Counts the text between the MAIN-TEXT-START / MAIN-TEXT-END markers, i.e. everything except
the title block and the reference list. Figure and table environments (captions and table
cells) are removed. Section headings are reported separately. LaTeX commands are stripped,
but the text inside \code{...} is counted; \cite{...} and \label{...} keys are dropped and
\ref{...} counts as one word (the printed number). A word is any whitespace-separated token
that contains a letter or a digit.
"""
import re
import sys
from pathlib import Path

TEX = Path(__file__).with_name("overleaf").joinpath("main.tex").read_text(encoding="utf-8")
MAIN = TEX.split("% MAIN-TEXT-START", 1)[1].split("% MAIN-TEXT-END", 1)[0]
SECTION = r"\\section\{((?:[^{}]|\{[^{}]*\})*)\}"


def words(text: str) -> list[str]:
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", " ", text, flags=re.S)
    text = re.sub(SECTION, " ", text)
    text = re.sub(r"\\(cite|label)\{[^}]*\}", " ", text)
    text = re.sub(r"\\ref\{[^}]*\}", "1", text)
    text = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", text)
    text = text.replace("~", " ").replace("\\\\", " ")
    text = re.sub(r"\\(code|textbf|emph|textit)\{", "{", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = re.sub(r"[{}$]", " ", text)
    return [w for w in text.split() if re.search(r"[A-Za-z0-9]", w)]


headings = re.findall(SECTION, MAIN)
body = words(MAIN)
head = [w for h in headings for w in re.sub(r"\\[a-zA-Z]+|[{}$]", " ", h).split()
        if re.search(r"[A-Za-z0-9]", w)]
print(f"numbered sections: {len(headings)}")
for i, h in enumerate(headings, 1):
    print(f"  {i}. {h}")
print(f"main-text words (body paragraphs; no headings, figures, tables): {len(body)}")
print(f"heading words: {len(head)}; body + headings: {len(body) + len(head)}")
if "--per-section" in sys.argv:
    chunks = re.split(SECTION, MAIN)
    for title, text in zip(chunks[1::2], chunks[2::2]):
        print(f"  {len(words(text)):4d}  {title}")
