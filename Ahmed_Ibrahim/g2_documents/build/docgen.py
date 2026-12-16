"""Shared helpers for the Mid Defense documents (python-docx).

Layout follows the SEECS FYP SRS template (Annex-B, FYP-SRS.pdf): NUST / SEECS / Department of Computing title page, version, team,
advisor, date, then a table of contents and a revision history. Fields (contents, captions, page numbers) are updated
afterwards by update_fields.ps1 through Microsoft Word.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
SYSTEM = "Ternary-Diagnostic: 1.58-bit Multimodal Edge Intelligence for Rural Healthcare"
SHORT = "Ternary-Diagnostic"
TEAM = [("Malik Muhammad Hassaan", "460233"), ("Furqan Ahmad Basra", "462974"), ("Ahmed Ibrahim", "464503")]
ADVISOR = "Muhammad Khuram Shahzad"
CO_ADVISOR = "Syed Imran Ali"
DATE = "December 2026"
BLACK = RGBColor(0, 0, 0)


# ----- low-level XML helpers -----

def _field(paragraph, instruction: str, placeholder: str = " ") -> None:
    """Inserts a Word field (TOC, SEQ, PAGE ...); Word computes its value when fields are updated."""
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)
    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    run._r.append(instr)
    run = paragraph.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run._r.append(sep)
    paragraph.add_run(placeholder)
    run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def _shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def _repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def _no_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


# ----- document -----

class Doc:
    def __init__(self, title: str, kind: str, version: str = "1.4") -> None:
        self.title, self.kind, self.version = title, kind, version
        self.captions: list[tuple[str, int, str, object]] = []  # (kind, number as Word will compute it, text, paragraph)
        self.d = Document()
        self._styles()
        section = self.d.sections[0]
        section.page_height, section.page_width = Cm(29.7), Cm(21.0)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Cm(2.54))
        self._cover()

    # styles
    def _styles(self) -> None:
        st = self.d.styles
        normal = st["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        pf = normal.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15
        for name, size, before in (("Heading 1", 16, 18), ("Heading 2", 13, 12), ("Heading 3", 12, 10)):
            h = st[name]
            h.font.name = "Times New Roman"
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.italic = name == "Heading 3"
            h.font.color.rgb = BLACK
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        cap = st["Caption"]
        cap.font.name = "Times New Roman"
        cap.font.size = Pt(10)
        cap.font.bold = True
        cap.font.italic = False
        cap.font.color.rgb = BLACK
        for name in ("List Bullet", "List Number"):
            st[name].font.name = "Times New Roman"
            st[name].font.size = Pt(12)

    def _cover(self) -> None:
        d = self.d
        for text, size, bold, space in (
            ("National University of Sciences & Technology (NUST)", 16, True, 4),
            ("School of Electrical Engineering and Computer Science (SEECS)", 13, True, 4),
            ("Department of Computing", 13, True, 60),
            ("Final Year Project", 14, False, 18),
            (self.kind, 22, True, 18),
            ("For", 12, False, 8),
            (SYSTEM, 16, True, 18),
            (f"Version {self.version}", 12, False, 50),
        ):
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(space)
            r = p.add_run(text)
            r.bold, r.font.size = bold, Pt(size)
        team = d.add_table(rows=1 + len(TEAM), cols=2)
        team.alignment = WD_TABLE_ALIGNMENT.CENTER
        team.style = "Table Grid"
        for c, text in enumerate(("Team member", "Registration No.")):
            cell = team.rows[0].cells[c]
            cell.text = ""
            cell.paragraphs[0].add_run(text).bold = True
            _shade(cell, "E7E6E6")
        for i, (name, reg) in enumerate(TEAM, start=1):
            team.rows[i].cells[0].text = name
            team.rows[i].cells[1].text = reg
        for row in team.rows:
            row.cells[0].width, row.cells[1].width = Cm(7), Cm(4)
            for cell in row.cells:
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for text, space in ((f"Advisor: {ADVISOR}", 4), (f"Co-Advisor: {CO_ADVISOR}", 30), (f"Date of preparation: {DATE}", 4)):
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6 if space == 4 else 0)
            p.paragraph_format.space_after = Pt(space)
            p.add_run(text).font.size = Pt(12)
        self.page_break()

    # front matter
    def contents(self, figures: bool = True, tables: bool = True) -> None:
        self.heading_plain("Table of Contents")
        _field(self.d.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "Right-click and choose Update Field.")
        if figures:
            self.heading_plain("List of Figures")
            _field(self.d.add_paragraph(), 'TOC \\h \\z \\c "Figure"', " ")
        if tables:
            self.heading_plain("List of Tables")
            _field(self.d.add_paragraph(), 'TOC \\h \\z \\c "Table"', " ")
        self.page_break()

    def revision_history(self, rows: list[tuple[str, str, str, str]]) -> None:
        self.heading_plain("Revision History")
        self.table(["Name", "Date", "Reason for changes", "Version"], rows, widths=[4.2, 2.6, 7.6, 1.6], caption=None)

    def review_table(self) -> None:
        """Reviewed By: filled in by hand by the advisors when they review this version."""
        self.heading_plain("Reviewed By")
        self.table(["Reviewer", "Role", "Date", "Comments", "Signature"],
                   [[ADVISOR, "Advisor", "", "", ""], [CO_ADVISOR, "Co-Advisor", "", "", ""]],
                   widths=[4.2, 2.4, 2.2, 5.0, 2.2], caption=None)

    def heading_plain(self, text: str) -> None:
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold, r.font.size = True, Pt(14)

    def start_body(self) -> None:
        """New section for the body, with header text and 'Page X of Y' in the footer."""
        section = self.d.add_section(WD_SECTION.NEW_PAGE)
        header = section.header
        header.is_linked_to_previous = False
        hp = header.paragraphs[0]
        hp.text = f"{SHORT}  |  {self.kind}  |  Version {self.version}"
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for r in hp.runs:
            r.font.size = Pt(9)
            r.italic = True
        footer = section.footer
        footer.is_linked_to_previous = False
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.add_run("Page ").font.size = Pt(9)
        _field(fp, "PAGE", "1")
        fp.add_run(" of ").font.size = Pt(9)
        _field(fp, "NUMPAGES", "1")

    # body
    def h1(self, text): return self.d.add_heading(text, level=1)
    def h2(self, text): return self.d.add_heading(text, level=2)
    def h3(self, text): return self.d.add_heading(text, level=3)

    def p(self, text: str, bold_lead: str | None = None, italic: bool = False, align_left: bool = False):
        para = self.d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT if align_left else WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_lead:
            para.add_run(bold_lead).bold = True
            if text and not bold_lead.endswith(" ") and not text.startswith((" ", ":", ",", ".")):
                text = " " + text
        run = para.add_run(text)
        run.italic = italic
        return para

    def bullets(self, items: list[str], style: str = "List Bullet") -> None:
        for item in items:
            para = self.d.add_paragraph(style=style)
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if item.startswith("**") and "**" in item[2:]:
                lead, rest = item[2:].split("**", 1)
                para.add_run(lead).bold = True
                para.add_run(rest)
            else:
                para.add_run(item)

    def numbered(self, items: list[str]) -> None:
        self.bullets(items, "List Number")

    def caption(self, kind: str, text: str) -> None:
        para = self.d.add_paragraph(style="Caption")
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = kind == "Table"
        para.add_run(f"{kind} ")
        number = 1 + sum(1 for c in self.captions if c[0] == kind)
        _field(para, f"SEQ {kind} \\* ARABIC", str(number))
        para.add_run(f": {text}")
        self.captions.append((kind, number, text, para))

    def figure(self, filename: str, caption: str, width_cm: float = 16.0) -> None:
        para = self.d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(FIGURES / filename), width=Cm(width_cm))
        self.caption("Figure", caption)

    def table(self, headers: list[str], rows: list[list | tuple], widths: list[float] | None = None,
              caption: str | None = None, size: float = 9.5, bold_first_col: bool = False):
        if caption:
            self.caption("Table", caption)
        t = self.d.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = t.rows[0]
        _repeat_header(hdr)
        for i, text in enumerate(headers):
            cell = hdr.cells[i]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(text))
            run.bold, run.font.size = True, Pt(size)
            cell.paragraphs[0].paragraph_format.keep_with_next = True   # never leave the header alone at a page end
            _shade(cell, "D9D9D9")
        for row in rows:
            cells = t.add_row().cells
            _no_split(t.rows[-1])
            for i, value in enumerate(row):
                cells[i].text = ""
                para = cells[i].paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1.0
                run = para.add_run(str(value))
                run.font.size = Pt(size)
                run.bold = bold_first_col and i == 0
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        spacer = self.d.add_paragraph()
        spacer.paragraph_format.space_after = Pt(2)
        return t

    def equation(self, text: str, number: str) -> None:
        t = self.d.add_table(rows=1, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        left, right = t.rows[0].cells
        left.width, right.width = Cm(14.5), Cm(1.5)
        lp = left.paragraphs[0]
        lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = lp.add_run(text)
        r.italic = True
        rp = right.paragraphs[0]
        rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rp.add_run(f"({number})")

    def page_break(self) -> None:
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def references(self, refs: list[str]) -> None:
        for i, ref in enumerate(refs, start=1):
            para = self.d.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            para.paragraph_format.left_indent = Cm(1.0)
            para.paragraph_format.first_line_indent = Cm(-1.0)
            para.paragraph_format.space_after = Pt(3)
            run = para.add_run(f"[{i}]\t{ref}")
            run.font.size = Pt(10.5)

    def ai_disclosure(self, section_number: str) -> None:
        self.h1(f"{section_number} Disclosure of AI Assistance")
        self.p("This disclosure is made under the FYDP Policy and SOP v1.5, which requires teams to declare AI-generated "
               "content and to follow the institutional AI-use policy.")
        self.table(["Item", "Statement"], [
            ["Tool", "Claude (Anthropic), used as a coding and writing assistant."],
            ["Used for", "Drafting parts of the source code and tests, generating diagrams, drafting and editing sections of "
                         "this document, and searching the literature."],
            ["Not used for", "Producing experimental results. Every number reported here comes from the project's own runs, "
                             "test reports or the cited sources, and is named with its source."],
            ["Team responsibility", "The team has read, checked and edited the content, verified each citation used, and "
                                    "takes full responsibility for the document and the code."],
        ], widths=[3.5, 12.5], caption=None)

    def reference_floats(self) -> list[str]:
        """Make sure every table and figure is referred to in the text (rubric: diagrams referenced in the text).

        A caption whose number no body paragraph mentions gets a reference: "(Table n)" appended to the body paragraph
        just before it when that paragraph is ordinary text in the same section, otherwise a short sentence
        "Table n lists ..." / "Figure n shows ..." inserted before it. Returns what was added, for the build log.
        """
        import re
        from docx.text.paragraph import Paragraph
        cap_ids = {id(c[3]._p) for c in self.captions}
        body = [p for p in self.d.paragraphs if id(p._p) not in cap_ids]
        mentioned: set[tuple[str, int]] = set()
        for p in body:
            for kind, nums in re.findall(r"\b(Table|Figure)s? ((?:\d+(?:\s*(?:-|–|to|and|,)\s*)?)+)", p.text):
                parts = [int(x) for x in re.findall(r"\d+", nums)]
                if re.search(r"\d\s*(?:-|–|to)\s*\d", nums) and len(parts) == 2:
                    parts = list(range(parts[0], parts[1] + 1))
                mentioned.update((kind, n) for n in parts)
        added = []
        for kind, n, text, para in self.captions:
            if (kind, n) in mentioned:
                continue
            prev = para._p.getprevious()
            while prev is not None and prev.tag.endswith("}p") and (
                    not "".join(t.text or "" for t in prev.iter() if t.tag.endswith("}t")).strip()):
                prev = prev.getprevious()  # skip empty paragraphs and the picture paragraph of a figure
            target = None
            if prev is not None and prev.tag.endswith("}p"):
                pp = Paragraph(prev, para._parent)
                style = pp.style.name if pp.style is not None else ""
                if style in ("Normal", "Body Text") and id(prev) not in cap_ids and pp.text.strip():
                    target = pp
            ref = f"{kind} {n}"
            if target is not None:
                runs = target.runs
                last = runs[-1]
                m = re.search(r"([.:;])\s*$", last.text)
                if m:
                    last.text = last.text[:m.start()] + f" ({ref})" + m.group(1)
                else:
                    target.add_run(f" ({ref})")
                added.append(f"{ref}: appended to the paragraph before it")
            else:
                verb = "lists" if kind == "Table" else "shows"
                low = lambda x: x[0].lower() + x[1:] if x[:2] != x[:2].upper() else x
                head, _, tail = text.rstrip(".").partition(": ")
                if "(" in head and ")" not in head:  # the colon sits inside brackets: do not split there
                    head, tail = text.rstrip("."), ""
                if tail:  # "Lung-sound pipeline: alternatives compared" -> "... alternatives compared for the lung-sound pipeline"
                    phrase = f"{low(tail)} for the {low(head)}"
                else:
                    phrase = low(head)
                if not phrase.split(" ", 1)[0].lower() in ("the", "a", "an", "how", "where", "what", "which", "who"):
                    phrase = "the " + phrase
                new = para.insert_paragraph_before(f"{ref} {verb} {phrase}.")
                new.style = self.d.styles["Normal"]
                new.paragraph_format.keep_with_next = True
                added.append(f"{ref}: new sentence")
        return added

    def save(self, name: str) -> Path:
        from paths import DOCS
        for line in self.reference_floats():
            print("   ref:", line)
        path = DOCS / name
        self.d.save(path)
        return path


def cite_only_used(document, refs: list[str]) -> list[str]:
    """Renumber [n] citations in order of first appearance and return only the cited references (IEEE style).

    Runs are visited once each, in reading order (paragraphs and tables interleaved, merged cells not repeated), so a
    reference first cited in a table gets the number of its position in the document. Tensor shapes must not be
    written as a bare [n] with n <= len(refs) (write [3 classes]); a bracket right after a word, such as a pytest id
    test_name[3], is not a citation.
    """
    import re
    from docx.oxml.ns import qn
    from docx.text.run import Run
    runs = [Run(r, None) for r in document.element.body.iter(qn("w:r"))]
    order: list[int] = []
    for run in runs:
        for n in re.findall(r"(?<![\w\]])\[(\d+)\]", run.text):
            if 1 <= int(n) <= len(refs) and int(n) not in order:
                order.append(int(n))
    new = {old: i for i, old in enumerate(order, start=1)}
    for run in runs:
        if "[" in run.text:
            run.text = re.sub(r"(?<![\w\]])\[(\d+)\]", lambda m: f"[{new[int(m.group(1))]}]" if int(m.group(1)) in new else m.group(0),
                              run.text)
    return [refs[n - 1] for n in order]
