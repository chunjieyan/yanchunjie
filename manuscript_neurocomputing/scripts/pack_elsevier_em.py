"""Build self-contained Elsevier Editorial Manager submission bundles:
  1. Neurocomputing_EM_Submission_Flat.zip
     Flat-root LaTeX source bundle for main.tex (zero nested subdirectories; ONLY files
     referenced by main.tex + references.bib, elsarticle.cls, elsarticle-num.bst, vector PDFs).
  2. Neurocomputing_Supplementary_Archive.zip
     Supplementary package with Supplementary_Material.pdf, all 28
     machine-readable CSV tables (supplementary_data/*.csv, incl. lmm_inputs.csv), Table 1 verification log
     (supplementary_data/table1_verification_log.txt), frozen split manifests, core
     training/evaluation/invariance-test scripts (src/*.py, tests/*.py), and table/figure builders.
"""
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
PROJ = ROOT.parent
OUT_FLAT = ROOT / "Neurocomputing_EM_Submission_Flat.zip"
OUT_SUPP = ROOT / "Neurocomputing_Supplementary_Archive.zip"


def flatten_tex(text: str) -> str:
    text = re.sub(r"\\input\{(?:tables|support)/([^}]+)\}", r"\\input{\1}", text)
    text = re.sub(r"\\includegraphics(\[[^\]]*\])?\{figures/([^}]+)\}", r"\\includegraphics\1{\2}", text)
    return text


def pack_flat_main() -> None:
    main_raw = (ROOT / "main.tex").read_text(encoding="utf-8")
    main_flat = flatten_tex(main_raw)
    needed_inputs = sorted(set(re.findall(r"\\input\{([^}]+)\}", main_flat)))
    needed_figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_flat)))

    with tempfile.TemporaryDirectory(prefix="elsevier_em_") as td:
        stage = Path(td)
        (stage / "main.tex").write_text(main_flat, encoding="utf-8", newline="\n")

        # Copy ONLY referenced support/tables .tex files (flattened)
        for inp in needed_inputs:
            src = (ROOT / "tables" / inp) if (ROOT / "tables" / inp).is_file() else (ROOT / "support" / inp)
            if not src.is_file():
                raise FileNotFoundError(f"Missing referenced \\input{{{inp}}}")
            (stage / inp).write_text(flatten_tex(src.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")

        # Copy ONLY referenced figures
        for fig in needed_figs:
            src = ROOT / "figures" / fig
            if not src.is_file():
                raise FileNotFoundError(f"Missing referenced figure {{{fig}}}")
            shutil.copy2(src, stage / fig)

        # Copy bibliography, class, and style
        for fname in ("references.bib", "elsarticle.cls", "elsarticle-num.bst"):
            shutil.copy2(ROOT / fname, stage / fname)

        # Verify zero unresolved refs in staged root
        all_tex = "\n".join(p.read_text(encoding="utf-8") for p in stage.glob("*.tex"))
        for target in re.findall(r"\\input\{([^}]+)\}", all_tex):
            if not (stage / target).is_file():
                raise FileNotFoundError(f"Unresolved \\input{{{target}}} in flat bundle!")
        for target in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", all_tex):
            if not (stage / target).is_file():
                raise FileNotFoundError(f"Unresolved figure {{{target}}} in flat bundle!")

        with zipfile.ZipFile(OUT_FLAT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(stage.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=p.name)

    print(f"[OK] Packed flat Elsevier EM bundle -> {OUT_FLAT} ({OUT_FLAT.stat().st_size / 1024:.1f} KB, "
          f"{len(needed_inputs)} tables/support, {len(needed_figs)} figures)")


def pack_supplementary_archive() -> None:
    with zipfile.ZipFile(OUT_SUPP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Standalone Supplementary Material PDF & source + clean reproducibility docs
        for fname in ("Supplementary_Material.pdf", "Supplementary_Material.tex",
                      "README_REPRODUCIBILITY.md", "Highlights.txt"):
            p = ROOT / fname
            if p.is_file():
                zf.write(p, arcname=fname)

        # All machine-readable CSV tables & verification logs
        for data_f in sorted((ROOT / "supplementary_data").iterdir()):
            if data_f.is_file() and data_f.suffix.lower() in (".csv", ".txt"):
                zf.write(data_f, arcname=f"supplementary_data/{data_f.name}")

        # Frozen split manifests & hashes
        man_dir = PROJ / "manifests"
        if man_dir.is_dir():
            for mf in sorted(man_dir.rglob("*")):
                if mf.is_file() and mf.stat().st_size < 5 * 1024 * 1024:
                    zf.write(mf, arcname=f"manifests/{mf.relative_to(man_dir).as_posix()}")

        # Core source code & invariance unit tests
        for sub in ("src", "tests"):
            s_dir = PROJ / sub
            if s_dir.is_dir():
                for sf in sorted(s_dir.glob("*.py")):
                    zf.write(sf, arcname=f"{sub}/{sf.name}")

        # Table & figure reproduction scripts
        for sc in sorted((ROOT / "scripts").glob("*.py")):
            zf.write(sc, arcname=f"scripts/{sc.name}")

    print(f"[OK] Packed Supplementary Code & Data Archive -> {OUT_SUPP} ({OUT_SUPP.stat().st_size / 1024:.1f} KB, "
          f"{len(list((ROOT / 'supplementary_data').glob('*.csv')))} CSVs)")


def verify_highlights() -> None:
    lines = [ln.strip() for ln in (ROOT / "Highlights.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert 3 <= len(lines) <= 5, f"Elsevier requires 3-5 highlights, got {len(lines)}"
    for i, ln in enumerate(lines, 1):
        body = ln[2:].strip() if ln.startswith("- ") else ln
        print(f"  Highlight {i} ({len(body)} chars <= 85): {body}")
        assert len(body) <= 85, f"Highlight {i} exceeds 85 chars ({len(body)})!"


def main() -> None:
    verify_highlights()
    pack_flat_main()
    pack_supplementary_archive()


if __name__ == "__main__":
    main()
