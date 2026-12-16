"""Builds a LaTeX version of the proposal from the same calls that build the Word document.

The builder calls the same helper (para, h1, table, ...) for both outputs, so the two stay identical in
content. Citations become \\cite{keys}; the bibliography is written in first-citation order, so the
numbers match the Word version. The output compiles with pdfLaTeX on Overleaf (standard packages only).
"""

import re

TOKEN = re.compile(r"(\*[^*]+\*|_\{[^}]*\}|\^\{[^}]*\})")
CITE = re.compile(r"\[(@[^\]]+)\]")
URL = re.compile(r"(https?://\S+)")
XREF = re.compile(r"\b(Table|Figure|Equation) (\d+)\b|\bSection (\d+(?:\.\d+)?)\b")
REF_LINK = re.compile(r"(https?://\S+|arXiv:\d{4}\.\d{4,5}|doi: 10\.\S+)")
SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)?)\.?\s")


def label_name(kind, number):
    return f"{kind}_{number.replace('.', '_')}"


def crossrefs(text):
    """Plain text -> escaped LaTeX in which 'Table 3', 'Section 4.4', ... are clickable."""
    out, last = [], 0
    for m in XREF.finditer(text):
        out.append(escape(text[last:m.start()]))
        kind, number = (m.group(1), m.group(2)) if m.group(1) else ("Section", m.group(3))
        out.append(f"\\hyperref[{label_name(kind, number)}]{{{kind}~{number}}}")
        last = m.end()
    out.append(escape(text[last:]))
    return "".join(out)

UNICODE = {
    "–": "--", "—": "---", "“": "``", "”": "''", "’": "'", "‘": "`", "−": "$-$", "×": "$\\times$",
    "≈": "$\\approx$", "γ": "$\\gamma$", "Σ": "$\\Sigma$", "ε": "$\\varepsilon$", "·": "$\\cdot$",
    "•": "\\textbullet{}", "é": "\\'e", "ó": "\\'o", "ę": "\\k{e}", "ń": "\\'n", "≤": "$\\leq$",
    "≥": "$\\geq$", "→": "$\\rightarrow$", "°": "\\textdegree{}", "±": "$\\pm$", "…": "\\ldots{}",
    "\u00a0": "~", "ü": "\\\"u", "ö": "\\\"o", "á": "\\'a", "í": "\\'i",
}
SPECIAL = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
           "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}
SIZE = {12: "\\normalsize", 11: "\\small", 10: "\\footnotesize", 9.5: "\\footnotesize", 9: "\\scriptsize",
        8.5: "\\scriptsize"}


def escape(text):
    out = []
    for ch in text:
        if ch in SPECIAL:
            out.append(SPECIAL[ch])
        elif ch in UNICODE:
            out.append(UNICODE[ch])
        elif ord(ch) > 127:
            raise ValueError(f"no LaTeX mapping for character {ch!r} (U+{ord(ch):04X}) in: {text[:80]}")
        else:
            out.append(ch)
    return "".join(out)


def rich(text):
    """Markup of the Word builder (*italic*, _{sub}, ^{sup}, [@cite]) -> LaTeX."""
    pieces = []
    last = 0
    for m in CITE.finditer(text):
        pieces.append(("text", text[last:m.start()]))
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        pieces.append(("cite", keys))
        last = m.end()
    pieces.append(("text", text[last:]))
    out = []
    for kind, value in pieces:
        if kind == "cite":
            out.append("\\cite{" + ",".join(value) + "}")
            continue
        for part in TOKEN.split(value):
            if not part:
                continue
            if part.startswith("*") and part.endswith("*") and len(part) > 1:
                out.append("\\textit{" + escape(part[1:-1]) + "}")
            elif part.startswith("_{"):
                out.append("\\textsubscript{" + escape(part[2:-1]) + "}")
            elif part.startswith("^{"):
                out.append("\\textsuperscript{" + escape(part[2:-1]) + "}")
            else:
                out.append(crossrefs(part))
    return "".join(out)


def reference(text):
    """One bibliography entry: italics, and clickable URLs, DOIs and arXiv identifiers."""
    out, last = [], 0
    for m in REF_LINK.finditer(text):
        out.append(rich(text[last:m.start()]))
        token = m.group(1)
        if token.startswith("http"):
            out.append("\\url{" + token + "}")
        elif token.startswith("arXiv:"):
            out.append("\\href{https://arxiv.org/abs/" + token[6:] + "}{" + escape(token) + "}")
        else:
            doi = token[len("doi: "):]
            out.append("\\href{https://doi.org/" + doi + "}{" + escape(token) + "}")
        last = m.end()
    out.append(rich(text[last:]))
    return "".join(out)


def colspec(widths, aligns):
    cols = []
    for k, w in enumerate(widths):
        a = aligns[k] if aligns else "L"
        ragged = {"L": "\\raggedright", "C": "\\centering", "R": "\\raggedleft"}[a]
        cols.append(f">{{{ragged}\\arraybackslash}}p{{\\dimexpr {w:.2f}in-2\\tabcolsep\\relax}}")
    return "".join(cols)


class TexDoc:
    def __init__(self):
        self.body = []
        self.pending_caption = None
        self.pending_note = None
        self.in_figure = False
        self.skip_heading = False
        self.eq_count = 0
        self.counts = {"Table": 0, "Figure": 0}

    def raw(self, text):
        self.body.append(text)

    # ----- text blocks -----

    def heading(self, level, text):
        if text in ("LIST OF FIGURES", "LIST OF TABLES"):
            return  # printed by \listoffigures / \listoftables
        if text == "ABSTRACT":
            self.raw("\\section*{ABSTRACT}\n\\phantomsection\\addcontentsline{toc}{section}{ABSTRACT}\n")
            return
        cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[level]
        t = escape(text)
        m = SECTION_NUMBER.match(text)
        label = f"\\label{{{label_name('Section', m.group(1))}}}" if m else ""
        self.raw(f"\\{cmd}*{{{t}}}\n\\phantomsection{label}\\addcontentsline{{toc}}{{{cmd}}}{{{t}}}\n")

    def para(self, text, align="J", size=None, italic=False):
        body = rich(text)
        if italic:
            body = "\\textit{" + body + "}"
        if size and size != 12:
            body = "{" + SIZE[size] + " " + body + "\\par}"
        if self.pending_caption is not None:
            self.pending_note = body
            return
        if align == "C":
            self.raw("\\begin{center}\n" + body + "\n\\end{center}\n")
        else:
            self.raw(body + "\n")

    def bullets(self, items):
        self.raw("\\begin{itemize}\n" + "".join(f"  \\item {rich(i)}\n" for i in items) + "\\end{itemize}\n")

    def numbered(self, items):
        self.raw("\\begin{enumerate}[label=\\arabic*.]\n" + "".join(f"  \\item {rich(i)}\n" for i in items)
                 + "\\end{enumerate}\n")

    def callout(self, label, text):
        lines = [rich(line) for line in text.split("\n")]
        body = "\\textbf{" + escape(label) + "} " + lines[0] + "".join("\\par " + l for l in lines[1:])
        self.raw("\\begin{calloutbox}\n" + body + "\n\\end{calloutbox}\n")

    def equation(self, latex):
        self.eq_count += 1
        self.raw("\\begin{equation}\n" + latex + f"\n\\label{{Equation_{self.eq_count}}}\n\\end{{equation}}\n")

    def page_break(self):
        self.raw("\\clearpage\n")

    # ----- floats -----

    def caption(self, kind, text):
        if kind == "Figure" and self.in_figure:
            return
        self.pending_caption = rich(text)

    def figure(self, filename, width, text):
        self.counts["Figure"] += 1
        self.raw("\\begin{figure}[H]\n\\centering\n"
                 f"\\includegraphics[width={width:.2f}in]{{{filename}}}\n"
                 f"\\caption{{{rich(text)}}}\\label{{Figure_{self.counts['Figure']}}}\n\\end{{figure}}\n")

    def _open_table(self):
        cap = self.pending_caption
        note = self.pending_note
        self.pending_caption = self.pending_note = None
        self.counts["Table"] += 1
        out = "\\begin{table}[H]\n\\centering\n" + f"\\caption{{{cap}}}\\label{{Table_{self.counts['Table']}}}\n"
        if note:
            out += "{\\centering " + note + "}\n\\vspace{2pt}\n"
        return out

    def table(self, headers, rows, widths, size=10, aligns=None, bold_last=False, bold_rows=()):
        out = self._open_table()
        out += SIZE[size] + "\n\\begin{tabular}{" + colspec(widths, aligns) + "}\n\\toprule\n"
        out += "\\rowcolor{headgray} " + " & ".join("\\textbf{" + self._cell(h) + "}" for h in headers) \
            + " \\\\\n\\midrule\n"
        for ri, r in enumerate(rows):
            bold = (bold_last and ri == len(rows) - 1) or ri in bold_rows
            cells = [self._cell(v) for v in r]
            if bold:
                cells = ["\\textbf{" + c + "}" if c else "" for c in cells]
                out += "\\rowcolor{rowgray} "
            out += " & ".join(cells) + " \\\\\n"
            out += "\\bottomrule\n" if ri == len(rows) - 1 else "\\arrayrulecolor{lightrule}\\midrule\\arrayrulecolor{black}\n"
        out += "\\end{tabular}\n\\end{table}\n"
        self.raw(out)

    @staticmethod
    def _cell(value):
        return "\\newline ".join(rich(line) for line in str(value).split("\n"))

    def gantt(self, periods, activities, gates, sem_labels, colours=None, gate_fill=None):
        colours = colours or {}
        out = self._open_table()
        n = len(periods)
        half = n // 2
        spec = ">{\\raggedright\\arraybackslash}p{\\dimexpr 2.40in-2\\tabcolsep\\relax}|" \
            + "|".join([">{\\centering\\arraybackslash}p{\\dimexpr 0.45in-2\\tabcolsep\\relax}"] * n)
        out += "\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{" + spec + "}\n\\toprule\n"
        # The label sits in the second header row (\multirow{-2}) so that row's shading does not cover it.
        out += ("\\rowcolor{headgray} & "
                f"\\multicolumn{{{half}}}{{c|}}{{\\textbf{{{escape(sem_labels[0])}}}}} & "
                f"\\multicolumn{{{n - half}}}{{c}}{{\\textbf{{{escape(sem_labels[1])}}}}} \\\\\n")
        out += "\\rowcolor{headgray} \\multirow{-2}{*}{\\textbf{Activity}} & " + " & ".join("{\\scriptsize\\textbf{" + escape(p) + "}}"
                                                     for p in periods) + " \\\\\n\\midrule\n"
        for name, span in activities:
            fill = f"\\cellcolor[HTML]{{{colours[name]}}}" if name in colours else "\\cellcolor{black}"
            cells = [fill if k in span else "" for k in range(n)]
            out += escape(name) + " & " + " & ".join(cells) + " \\\\\n"
            out += "\\arrayrulecolor{lightrule}\\midrule\\arrayrulecolor{black}\n"
        gate_cells = []
        for k in range(n):
            if k in gates:
                shade = f"\\cellcolor[HTML]{{{gate_fill}}}" if gate_fill else ""
                gate_cells.append(shade + "\\textbf{" + gates[k] + "}")
            else:
                gate_cells.append("")
        out += "\\rowcolor{rowgray} \\textbf{Gate evaluations} & " + " & ".join(gate_cells) + " \\\\\n\\bottomrule\n"
        out += "\\end{tabular}\n\\end{table}\n"
        self.raw(out)

    # ----- document -----

    def render(self, title, members, advisor, co_advisor, keywords_heading, bibliography, meta_title):
        names = "\\\\[4pt]\n".join("\\textbf{" + escape(m) + "}" for m in members)
        bib = "\n".join(f"\\bibitem{{{key}}} {reference(text)}" for key, text in bibliography)
        return PREAMBLE.replace("@@PDFTITLE@@", escape(meta_title)) + f"""
\\begin{{document}}

% ----------------------------------------------------------------- title page
\\begin{{titlepage}}
\\centering
\\vspace*{{0.9in}}
{{\\setlength{{\\fboxsep}}{{0pt}}\\rule{{\\textwidth}}{{1.5pt}}\\par\\vspace{{10pt}}
{{\\fontsize{{16}}{{20}}\\selectfont\\bfseries {escape(title)}\\par}}
\\vspace{{10pt}}\\rule{{\\textwidth}}{{0.6pt}}\\par}}
\\vspace{{36pt}}
Final Year Project Proposal\\\\[4pt]
by\\\\[24pt]
{names}\\\\[54pt]
\\textbf{{Advisor:}} {escape(advisor)}\\\\[6pt]
\\textbf{{Co-Advisor:}} {escape(co_advisor)}
\\vfill
School of Electrical Engineering and Computer Science\\\\
National University of Sciences and Technology\\\\
Islamabad, Pakistan\\\\[4pt]
(2026)
\\end{{titlepage}}

% ----------------------------------------------------------------- front matter
\\pagenumbering{{roman}}
\\pagestyle{{fancy}}
""" + "".join(self.body) + f"""
% ----------------------------------------------------------------- references
\\clearpage
\\section*{{9. REFERENCES}}
\\phantomsection\\label{{Section_9}}\\addcontentsline{{toc}}{{section}}{{9. REFERENCES}}
\\begingroup
\\renewcommand{{\\section}}[2]{{}}
\\small
\\begin{{thebibliography}}{{99}}
\\setlength{{\\itemsep}}{{3pt}}
{bib}
\\end{{thebibliography}}
\\endgroup

\\end{{document}}
"""


PREAMBLE = r"""% Ternary-Diagnostic: FYP-1 proposal (LaTeX version).
% Generated from the same source as the Word document. Compile with pdfLaTeX (for example on Overleaf);
% keep fig1_architecture.png in the same folder as this file.
\documentclass[12pt]{article}

\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{newtxtext,newtxmath}          % Times-style text and mathematics
\usepackage[letterpaper,top=1in,bottom=1in,left=1.25in,right=1.25in,headheight=15pt,footskip=0.5in]{geometry}
\usepackage{setspace}
\usepackage{etoolbox}
\usepackage{graphicx}
\usepackage{float}
\usepackage{array}
\usepackage{booktabs}
\usepackage[table]{xcolor}
\usepackage{multirow}
\usepackage{enumitem}
\usepackage{caption}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage[most]{tcolorbox}
\usepackage{cite}
\usepackage{url}
\usepackage[hidelinks,pdftitle={@@PDFTITLE@@}]{hyperref}

\onehalfspacing
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}

% ----- colours: black text, grey shading only
\definecolor{headgray}{HTML}{E7E6E6}
\definecolor{rowgray}{HTML}{F2F2F2}
\definecolor{lightrule}{HTML}{BFBFBF}
\definecolor{boxrule}{HTML}{808080}
\definecolor{headertext}{HTML}{595959}

% ----- headings
\titleformat{\section}{\normalfont\fontsize{14}{17}\bfseries}{}{0pt}{}[\vspace{2pt}\titlerule[0.6pt]]
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{}{0pt}{}
\titleformat{\subsubsection}{\normalfont\normalsize\bfseries\itshape}{}{0pt}{}
\titlespacing*{\section}{0pt}{24pt}{10pt}
\titlespacing*{\subsection}{0pt}{12pt}{4pt}
\titlespacing*{\subsubsection}{0pt}{8pt}{3pt}

% ----- running header and page numbers
\fancyhf{}
\fancyhead[L]{\footnotesize\itshape\color{headertext}Ternary-Diagnostic: FYP-1 Proposal}
\fancyhead[R]{\footnotesize\color{headertext}NUST SEECS}
\fancyfoot[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{{\color{boxrule}\hrule width\headwidth height\headrulewidth\vskip-\headrulewidth}}

% ----- captions, lists, tables, boxes
\captionsetup{font=small,labelfont=bf,labelsep=colon,skip=4pt}
\captionsetup[table]{position=top}
\setlist{itemsep=2pt,topsep=2pt,parsep=0pt}
\setlength{\aboverulesep}{0pt}
\setlength{\belowrulesep}{0pt}
\setlength{\heavyrulewidth}{1.2pt}
\setlength{\lightrulewidth}{0.4pt}
\renewcommand{\arraystretch}{1.3}
\AtBeginEnvironment{table}{\singlespacing}
\newtcolorbox{calloutbox}{colback=rowgray,colframe=boxrule,boxrule=0.4pt,sharp corners,
  left=6pt,right=6pt,top=4pt,bottom=4pt,before skip=6pt,after skip=10pt}

\renewcommand{\contentsname}{TABLE OF CONTENTS}
\renewcommand{\listfigurename}{LIST OF FIGURES}
\renewcommand{\listtablename}{LIST OF TABLES}
"""
