"""Convert paper/draft.md into paper/main.tex (only the markdown this draft uses).

Usage:  python paper/md2tex.py && (cd paper && tectonic main.tex)
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).parent
UNI = {"−": r"\textminus{}", "×": r"$\times$", "Δ": r"$\Delta$", "²": r"\textsuperscript{2}", "≈": r"$\approx$",
       "→": r"$\rightarrow$", "α": r"$\alpha$", "≥": r"$\geq$", "≤": r"$\leq$", "±": r"$\pm$", "–": "--", "—": "---", "á": r"\'{a}", "ä": '\\"{a}'}


def esc(t: str) -> str:
    t = t.replace("\\|", "|").replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        t = t.replace(a, b)
    t = t.replace(r"\textbackslash\{\}", r"\textbackslash{}")
    return t


def inline(t: str) -> str:
    codes = []
    t = re.sub(r"`([^`]*)`", lambda m: codes.append(m.group(1)) or f"\0{len(codes) - 1}\0", t)
    t = esc(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", t)
    t = re.sub(r"\[(\d+)\]", r"[\1]", t)
    for k, v in UNI.items():
        t = t.replace(k, v)
    t = re.sub("\0(\\d+)\0", lambda m: r"\texttt{" + esc(codes[int(m.group(1))]) + "}", t)
    t = re.sub(r'"([^"]*)"', r"``\1''", t)
    return t


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows]
    head, body = cells[0], [c for c in cells[2:]]
    n = len(head)
    spec = "@{}>{\\raggedright\\arraybackslash}X" + ">{\\raggedright\\arraybackslash}X" * (n - 1) + "@{}"
    out = [r"\begin{table}[H]\centering\footnotesize", r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule",
           " & ".join(r"\textbf{" + inline(h) + "}" for h in head) + r" \\", r"\midrule"]
    out += [" & ".join(inline(c) for c in (r + [""] * (n - len(r)))[:n]) + r" \\" for r in body]
    out += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    return "\n".join(out)


def main() -> None:
    lines = (HERE / "draft.md").read_text().splitlines()
    title = lines[0].lstrip("# ").strip()
    out = [r"\documentclass[11pt]{article}", r"\usepackage[a4paper,margin=2.3cm]{geometry}",
           r"\usepackage{textcomp,booktabs,tabularx,array,graphicx,amsmath,microtype,float}",
           r"\usepackage{iftex}\ifPDFTeX\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\fi\usepackage{lmodern}", r"\usepackage[hidelinks]{hyperref}",
           r"\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}",
           r"\title{" + inline(title) + "}",
           r"\author{Ishan Kumar\\ \small Newton School of Technology, Bengaluru}", r"\date{December 2026}",
           r"\begin{document}", r"\maketitle"]
    i, in_abstract, lst = 1, False, []

    def close_lists(level: int = 0) -> None:
        while len(lst) > level:
            out.append(r"\end{" + lst.pop() + "}")

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("**Ishan Kumar**") or s.startswith("*Working draft") or s == "---":
            i += 1; continue
        if s.startswith("## ") or s.startswith("### "):
            close_lists()
            if in_abstract:
                out.append(r"\end{abstract}"); in_abstract = False
            name = s.lstrip("# ").strip()
            if name == "Abstract":
                out.append(r"\begin{abstract}"); in_abstract = True
            elif s.startswith("### "):
                out.append(r"\subsection*{" + inline(name) + "}")
            else:
                name = re.sub(r"^\d+\.\s*", "", name)
                star = "*" if name == "Reproducibility" else ""
                out.append(rf"\section{star}{{" + inline(name) + "}")
            i += 1; continue
        if s.startswith("|"):
            close_lists()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            out.append(table(rows)); continue
        m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
        if m:
            close_lists()
            cap = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*Figure"):
                cap = lines[j].strip().strip("*")
                cap = re.sub(r"^Figure \d+\.\s*", "", cap)
                i = j
            out += [r"\begin{figure}[H]\centering", r"\includegraphics[width=\linewidth]{" + m.group(2) + "}",
                    r"\caption{" + inline(cap) + "}", r"\end{figure}"]
            i += 1; continue
        mb = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", ln)
        if mb:
            level = len(mb.group(1)) // 2 + 1
            kind = "itemize" if mb.group(2) in "-*" else "enumerate"
            while len(lst) > level:
                out.append(r"\end{" + lst.pop() + "}")
            if len(lst) < level:
                out.append(r"\begin{" + kind + "}" + (r"\setlength{\itemsep}{1pt}" if True else ""))
                lst.append(kind)
            out.append(r"\item " + inline(mb.group(3)))
            i += 1; continue
        if not s:
            close_lists()
            out.append("")
            i += 1; continue
        close_lists()
        out.append(inline(s))
        i += 1
    close_lists()
    if in_abstract:
        out.append(r"\end{abstract}")
    out.append(r"\end{document}")
    (HERE / "main.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
