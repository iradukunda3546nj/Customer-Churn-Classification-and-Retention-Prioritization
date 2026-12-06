"""Build the two submission archives (run from the project root: python report/package.py).

  archives/submission/Report_IRADUKUNDA_cleveri_overleaf.zip   Overleaf project (main.tex at the root)
  archives/submission/FinalProject_IRADUKUNDA_cleveri.zip      project submission (Section 13 of the brief):
                                                  repository structure, notebook with outputs,
                                                  saved model, tests, requirements, README, data

Run it again after any edit to the report or the code: both archives are rebuilt from the
current files. Local-only material is left out: web/node_modules, build output, caches,
scored customer files (outputs/), compiled PDFs, archives and review screenshots.
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OVERLEAF = ROOT / "report" / "overleaf"
OUT = ROOT / "archives" / "submission"  # git-ignored
OVERLEAF_ZIP = OUT / "Report_IRADUKUNDA_cleveri_overleaf.zip"
PROJECT_ZIP = OUT / "FinalProject_IRADUKUNDA_cleveri.zip"
TOP = "FinalProject_IRADUKUNDA_cleveri"

EXCLUDE_PARTS = {"node_modules", "dist", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
                 "outputs", "web-review-screenshots", ".git", "archives"}
EXCLUDE_SUFFIXES = {".zip", ".pyc"}


def overleaf_zip() -> list[str]:
    files = ["main.tex", "references.bib", "IEEEtran.bst", "README.txt",
             *sorted(p.relative_to(OVERLEAF).as_posix() for p in (OVERLEAF / "figures").iterdir())]
    with zipfile.ZipFile(OVERLEAF_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(OVERLEAF / f, f)
    return files


def project_files() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    keep = []
    for rel in listed:
        path = ROOT / rel
        parts = set(Path(rel).parts)
        if not path.is_file() or parts & EXCLUDE_PARTS or path.suffix in EXCLUDE_SUFFIXES:
            continue
        if rel.startswith("report/") and not (rel.startswith("report/overleaf/")
                                              or rel.count("/") == 1 and path.suffix in (".py", ".json")):
            continue  # report working material (brief screenshots, review copies) stays local
        if path.suffix == ".pdf" and not (rel.startswith("docs/") or rel.startswith("report/overleaf/figures/")):
            continue  # compiled report PDFs are submitted separately
        keep.append(path)
    return keep


def project_zip() -> list[str]:
    names = []
    with zipfile.ZipFile(PROJECT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for path in project_files():
            name = f"{TOP}/{path.relative_to(ROOT).as_posix()}"
            z.write(path, name)
            names.append(name)
    return names


def verify(archive: Path, base: Path, names: list[str], prefix: str = "") -> None:
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in names:
            rel = name[len(prefix):] if prefix else name
            assert z.read(name) == (base / rel).read_bytes(), name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = overleaf_zip()
    verify(OVERLEAF_ZIP, OVERLEAF, files)
    print(f"{OVERLEAF_ZIP.relative_to(ROOT)}: {len(files)} files, verified")
    names = project_zip()
    verify(PROJECT_ZIP, ROOT, names, prefix=f"{TOP}/")
    size = PROJECT_ZIP.stat().st_size / 1e6
    print(f"{PROJECT_ZIP.relative_to(ROOT)}: {len(names)} files, {size:.1f} MB, verified")


if __name__ == "__main__":
    main()
