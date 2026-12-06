"""Build the 2102666 final report DOCX (and PDF via LibreOffice) from the Markdown source.

Visual style mirrors /workspace/trashbin/proposal-v3.pdf (Microsoft Word, A4):
  * Arial throughout, black text; 14 pt bold document title, 10 pt bold numbered headings,
    10 pt body (single spacing, ragged right, 4 pt after), 9 pt tables and 9 pt italic closing note
  * tables with a full 0.5 pt black grid, no shading, plain 9 pt header row
  * "Label: value" title block (Title / Team / Course / Route), round bullets with hanging indent
  * margins: top 1.8 cm, bottom 2.0 cm, left 2.0 cm, right 1.9 cm; no header or footer
Usage: python3 build_report.py
"""
import re, os, subprocess
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "2102666_Final_Report_6630261121"
MD = os.path.join(HERE, BASE + ".md")
DOCX = os.path.join(HERE, BASE + ".docx")

FONT = "Arial"
from PIL import ImageFont  # Liberation Sans is metric-compatible with Arial: used to size table columns
_REG = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 9)
_BOLD = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 9)
BLACK = RGBColor(0, 0, 0)
BODY_PT, TABLE_PT, TITLE_PT, NOTE_PT = 10, 9, 14, 9
LM, RM = 2.0, 1.9
CONTENT_W_CM = 21.0 - LM - RM

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin, sec.right_margin = Cm(LM), Cm(RM)
sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(2.0)
sec.header_distance = sec.footer_distance = Cm(1.25)

def set_font(run, size=None, bold=None, italic=None):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    if size: run.font.size = Pt(size)
    if bold is not None: run.font.bold = bold
    if italic is not None: run.font.italic = italic
    run.font.color.rgb = BLACK

st = doc.styles["Normal"]
st.font.name = FONT; st.font.size = Pt(BODY_PT); st.font.color.rgb = BLACK
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
pf = st.paragraph_format
pf.space_before = Pt(0); pf.space_after = Pt(4); pf.line_spacing = 1.0

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")

def add_inline(p, text, size=BODY_PT, bold=False, italic=False):
    for part in INLINE.split(text):
        if not part: continue
        if part.startswith("**") and part.endswith("**"):
            for sub in re.split(r"(`[^`]+`)", part[2:-2]):
                if not sub: continue
                txt = sub[1:-1].replace(" ", "\u00a0") if sub.startswith("`") else sub
                set_font(p.add_run(txt), size, bold=True, italic=italic)
        elif part.startswith("`") and part.endswith("`"):
            # identifiers stay in Arial (the proposal uses no monospace); keep them on one line
            set_font(p.add_run(part[1:-1].replace(" ", "\u00a0")), size, bold=bold, italic=italic)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            set_font(p.add_run(part[1:-1]), size, bold=bold, italic=True)
        else:
            set_font(p.add_run(part), size, bold=bold, italic=italic)

def para(space_before=0, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT, keep=False):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_before = Pt(space_before); p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep
    return p

def grid_borders(table):
    tblPr = table._element.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)
    m = OxmlElement("w:tblCellMar")
    for k, v in (("top", 0), ("left", 85), ("bottom", 0), ("right", 85)):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblPr.append(m)

def add_table(rows, aligns):
    hdr = rows[0]; ncol = len(hdr)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    t.autofit = False
    grid_borders(t)
    PAD = 0.30 + 0.10  # cell margins (2 x 85 dxa) + safety
    def tw_cm(x, bold=False):
        f = _BOLD if bold else _REG
        return f.getlength(x) / 72 * 2.54
    def clean(x): return re.sub(r"[*`]", "", x)
    def eff(x): return tw_cm(clean(x), "**" in x)
    def longest_word(x): return max((tw_cm(w, "**" in x) for w in clean(x).split()), default=0.2)
    desired = [max(max(eff(r[i]) for r in rows[1:]), longest_word(hdr[i])) + PAD for i in range(ncol)]
    minw = [max(longest_word(r[i]) for r in rows) + PAD for i in range(ncol)]
    protected = [any(re.search(r"\[\d", r[i]) for r in rows[1:]) for i in range(ncol)]
    W = CONTENT_W_CM
    if sum(desired) > W:
        free = W - sum(d for d, p in zip(desired, protected) if p)
        idx = [k for k in range(ncol) if not protected[k]]
        lo, hi = 0.0, max(desired)
        for _ in range(60):
            mid = (lo + hi) / 2
            if sum(max(min(desired[k], mid), minw[k]) for k in idx) > free: hi = mid
            else: lo = mid
        for k in idx: desired[k] = max(min(desired[k], lo), minw[k])
    else:
        extra = (min(W, sum(desired) * 1.12) - sum(desired)) / ncol
        desired = [d + extra for d in desired]
    tblPr = t._element.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    tw = tblPr.find(qn("w:tblW"))
    if tw is None: tw = OxmlElement("w:tblW"); tblPr.append(tw)
    tw.set(qn("w:w"), str(int(sum(desired) / 2.54 * 1440))); tw.set(qn("w:type"), "dxa")
    for ci, col in enumerate(t.columns): col.width = Cm(desired[ci])
    for ri, r in enumerate(rows):
        row = t.rows[ri]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0: trPr.append(OxmlElement("w:tblHeader"))
        for ci, txt in enumerate(r):
            c = row.cells[ci]; c.width = Cm(desired[ci])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if ri < len(rows) - 1: p.paragraph_format.keep_with_next = True
            a = aligns[ci]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if a == "r" else (WD_ALIGN_PARAGRAPH.CENTER if a == "c" else WD_ALIGN_PARAGRAPH.LEFT)
            add_inline(p, txt.replace("**", "") if ri == 0 else txt, size=TABLE_PT)
    sp = para(space_after=0); sp.paragraph_format.line_spacing = Pt(6)

def parse_row(line):
    s = line.strip().strip("|")
    return [c.strip() for c in s.split("|")]

lines = open(MD, encoding="utf-8").read().splitlines()
i = 0
while i < len(lines):
    ln = lines[i]
    if not ln.strip():
        i += 1; continue
    if ln.strip() == "PAGEBREAK":
        from docx.enum.text import WD_BREAK
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        i += 1; continue
    if ln.startswith("# "):
        p = para(space_after=7, keep=True)
        set_font(p.add_run(ln[2:].strip()), TITLE_PT, bold=True)
        i += 1; continue
    if ln.startswith("## ") or ln.startswith("### "):
        txt = ln.split(" ", 1)[1].strip()
        p = para(space_before=6 if ln.startswith("## ") else 3, space_after=3, keep=True)
        add_inline(p, txt, size=BODY_PT, bold=True)
        i += 1; continue
    if ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            rows.append(lines[i]); i += 1
        sep = parse_row(rows[1])
        aligns = ["r" if s.endswith(":") and not s.startswith(":") else ("c" if s.startswith(":") and s.endswith(":") else "l") for s in sep]
        add_table([parse_row(rows[0])] + [parse_row(r) for r in rows[2:]], aligns); continue
    m = re.match(r"!\[(.*)\]\((.*)\)", ln.strip())
    if m:
        cap, path = m.group(1), os.path.normpath(os.path.join(HERE, m.group(2)))
        p = para(space_before=2, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER, keep=True)
        p.add_run().add_picture(path, width=Cm(12.0))
        c = para(space_after=6)
        add_inline(c, cap, size=NOTE_PT)
        i += 1; continue
    if re.match(r"\*\*Table \d+\.\*\*", ln):
        p = para(space_before=2, space_after=2, keep=True)
        add_inline(p, ln.strip(), size=NOTE_PT)
        i += 1; continue
    if ln.startswith("> "):
        p = para(space_before=1, space_after=4, align=WD_ALIGN_PARAGRAPH.CENTER)
        add_inline(p, ln[2:].strip())
        i += 1; continue
    if ln.startswith("- "):
        p = para(space_after=2)
        p.paragraph_format.left_indent = Cm(0.63); p.paragraph_format.first_line_indent = Cm(-0.45)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.63))
        set_font(p.add_run("•\t"), BODY_PT)
        add_inline(p, ln[2:].strip())
        i += 1; continue
    if ln.startswith("NOTE: "):
        p = para(space_before=8, space_after=0)
        add_inline(p, ln[6:].strip(), size=NOTE_PT, italic=True)
        i += 1; continue
    m = re.match(r"(\d+)\.\s+(.*)", ln)
    if m:  # references
        p = para(space_after=2)
        p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.7))
        set_font(p.add_run(f"[{m.group(1)}]\t"), NOTE_PT)
        add_inline(p, m.group(2), size=NOTE_PT)
        i += 1; continue
    p = para()
    add_inline(p, ln.strip())
    i += 1

doc.core_properties.title = "Term Project Final Report: Transfer-Learning Object Detection of Waste Items for an Educational Guided-Sorting Station on Embedded Hardware"
doc.core_properties.author = "Phurich Chuenchaikit (6630261121)"
doc.core_properties.subject = "2102666 Fundamentals of Deep Learning and Applications"
doc.save(DOCX)
print("saved", DOCX)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", HERE, DOCX], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("pdf done")
