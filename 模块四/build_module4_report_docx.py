"""Build a typeset DOCX for the Module 4 report, which is then exported to PDF.

The input is REPORT_MODULE4.md.  The Markdown subset used by that report is
covered here: headings, paragraphs, bullets, numbered lists, block quotes,
pipe tables, fenced code blocks, bold/italic text, inline code and images.
"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
REPORT = HERE / "REPORT_MODULE4.md"
OUTPUT = HERE / "模块4实验报告.docx"

BODY_FONT = "Microsoft YaHei"
CODE_FONT = "Consolas"
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
MUTED = RGBColor(0x59, 0x59, 0x59)
LIGHT_RULE = "B7C4D6"
TABLE_HEADER_FILL = "DCE6F1"
CODE_FILL = "F3F5F8"

INLINE_RE = re.compile(r"(\*\*.*?\*\*|`[^`]*`)")
ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")


def set_font(run, name=BODY_FONT, size=None, bold=None, italic=None, color=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_east_asian(style, name=BODY_FONT):
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:eastAsia"), name)


def add_inline(paragraph, text, size=10.5, color=None, bold=False, italic=False):
    """Add text with **bold** and `code` fragments to one paragraph."""
    for token in INLINE_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) >= 4:
            run = paragraph.add_run(token[2:-2])
            set_font(run, size=size, bold=True, italic=italic, color=color)
        elif token.startswith("`") and token.endswith("`") and len(token) >= 2:
            run = paragraph.add_run(token[1:-1])
            set_font(run, name=CODE_FONT, size=size - 0.8, bold=bold, italic=False,
                     color=RGBColor(0x8B, 0x1E, 0x4F))
        else:
            run = paragraph.add_run(token)
            set_font(run, size=size, bold=bold, italic=italic, color=color)


def add_shading(element, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    element.append(shd)


def add_left_border(paragraph, color=LIGHT_RULE, size="18"):
    ppr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), size)
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), color)
    borders.append(left)
    ppr.append(borders)


def add_bottom_border(paragraph, color=LIGHT_RULE, size="8"):
    ppr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    ppr.append(borders)


def add_page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    run._r.append(instr)

    run = paragraph.add_run()
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.append(separate)

    run = paragraph.add_run("1")
    set_font(run, size=8.5, color=MUTED)

    run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def style_document(document):
    normal = document.styles["Normal"]
    set_east_asian(normal)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.28
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.space_before = Pt(0)

    for style_name, size, before, after in (
        ("Heading 1", 17, 16, 7),
        ("Heading 2", 13, 12, 5),
        ("Heading 3", 11.5, 9, 4),
    ):
        style = document.styles[style_name]
        set_east_asian(style)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.line_spacing = 1.15

    # The default Title style is blue Calibri; the cover uses explicit runs.
    for style_name in ("Title", "Subtitle"):
        style = document.styles[style_name]
        set_east_asian(style)


def setup_page(document):
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    section.different_first_page_header_footer = True

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = hp.add_run("模块 4 · 利用眼底血管解剖结构定位关键点")
    set_font(run, size=8.5, color=MUTED)
    add_bottom_border(hp, color="D0D7E2", size="4")

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("模块 4 实验报告  ·  第 ")
    set_font(run, size=8.5, color=MUTED)
    add_page_field(fp)
    run = fp.add_run(" 页")
    set_font(run, size=8.5, color=MUTED)


def add_cover(document):
    for _ in range(4):
        document.add_paragraph()

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("模块 4")
    set_font(run, size=15, bold=True, color=ACCENT)

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run("实验报告")
    set_font(run, size=30, bold=True, color=RGBColor(0x16, 0x2B, 0x45))

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    run = p.add_run("利用眼底血管解剖结构定位关键点")
    set_font(run, size=17, bold=False, color=RGBColor(0x33, 0x33, 0x33))

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    run = p.add_run("FIRE / VISTEL  ·  结构关键点检索路线")
    set_font(run, size=11, color=MUTED)

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(38)
    run = p.add_run("FIRE R@1  0.976    |    VISTEL R@1  1.000")
    set_font(run, size=12, bold=True, color=ACCENT)

    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(40)
    run = p.add_run("2026 年 12 月 26 日")
    set_font(run, size=11, color=MUTED)

    document.add_page_break()


def add_body_paragraph(document, text):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_inline(p, text)
    return p


def add_list_item(document, marker, text, bullet=False):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0.7)
    p.paragraph_format.first_line_indent = Cm(-0.45)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.22
    run = p.add_run(f"{marker} ")
    set_font(run, size=11, bold=bullet, color=ACCENT)
    add_inline(p, text)
    return p


def add_quote(document, text):
    p = document.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.right_indent = Cm(0.35)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.2
    add_shading(p._p.get_or_add_pPr(), "F7F9FB")
    add_left_border(p)
    add_inline(p, text, size=9.8, color=RGBColor(0x44, 0x44, 0x44), italic=True)
    return p


def add_code_block(document, lines):
    p = document.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.3)
    p.paragraph_format.right_indent = Cm(0.2)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_together = True
    add_shading(p._p.get_or_add_pPr(), CODE_FILL)
    add_left_border(p, color="8FA6BF", size="18")
    for index, line in enumerate(lines):
        run = p.add_run(line)
        set_font(run, name=CODE_FONT, size=8.2, color=RGBColor(0x1B, 0x1B, 0x1B))
        if index < len(lines) - 1:
            run.add_break()
    return p


def add_image(document, alt, filename):
    path = HERE / filename
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        width_px, height_px = image.size
    max_width = Cm(16.0)
    max_height = Cm(17.2)
    width = max_width
    height = int(width * height_px / width_px)
    if height > max_height:
        height = max_height
        width = int(height * width_px / height_px)
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=width, height=height)

    cap = document.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    run = cap.add_run(alt)
    set_font(run, size=8.8, italic=True, color=MUTED)


def parse_table(lines):
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return [], []
    alignments = []
    body_rows = []
    separator_found = False
    for index, row in enumerate(rows):
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in row if cell):
            separator_found = True
            for cell in row:
                if cell.startswith(":") and cell.endswith(":"):
                    alignments.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif cell.endswith(":"):
                    alignments.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    alignments.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        body_rows.append(row)
    if not separator_found:
        alignments = [WD_ALIGN_PARAGRAPH.LEFT] * len(rows[0])
    return body_rows, alignments


def add_table(document, lines):
    rows, alignments = parse_table(lines)
    if not rows:
        return
    columns = max(len(row) for row in rows)
    table = document.add_table(rows=len(rows), cols=columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for row_index, row in enumerate(rows):
        cells = table.rows[row_index].cells
        # Header row is repeated and must not be split.
        tr_pr = table.rows[row_index]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        if row_index == 0:
            tbl_header = OxmlElement("w:tblHeader")
            tr_pr.append(tbl_header)
        for column_index in range(columns):
            cell = cells[column_index]
            text = row[column_index] if column_index < len(row) else ""
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cell.paragraphs[0].paragraph_format.space_before = Pt(1.5)
            cell.paragraphs[0].paragraph_format.space_after = Pt(1.5)
            cell.paragraphs[0].paragraph_format.line_spacing = 1.05
            cell.paragraphs[0].alignment = alignments[column_index] if column_index < len(alignments) else WD_ALIGN_PARAGRAPH.LEFT
            add_inline(
                cell.paragraphs[0],
                text,
                size=8.6 if columns >= 5 else 9.0,
                bold=(row_index == 0),
            )
            if row_index == 0:
                add_shading(cell._tc.get_or_add_tcPr(), TABLE_HEADER_FILL)

    # A little breathing room after the table.
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.line_spacing = 0.6
    run = spacer.add_run("")
    set_font(run, size=4)


def build():
    markdown = REPORT.read_text(encoding="utf-8")
    lines = markdown.splitlines()

    document = Document()
    style_document(document)
    setup_page(document)
    add_cover(document)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            add_code_block(document, code_lines)
            continue

        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            add_table(document, table_lines)
            continue

        image_match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image_match:
            add_image(document, image_match.group(1), image_match.group(2))
            i += 1
            continue

        if stripped.startswith("# "):
            # The document title is rendered on the cover.
            i += 1
            continue
        if stripped.startswith("## "):
            heading = stripped[3:].strip().replace("`", "").replace("**", "")
            document.add_heading(heading, level=1)
            i += 1
            continue
        if stripped.startswith("### "):
            heading = stripped[4:].strip().replace("`", "").replace("**", "")
            document.add_heading(heading, level=2)
            i += 1
            continue
        if stripped == "---":
            i += 1
            continue
        if stripped.startswith("> "):
            add_quote(document, stripped[2:].strip())
            i += 1
            continue

        ordered = ORDERED_RE.match(stripped)
        if ordered:
            add_list_item(document, f"{ordered.group(1)}.", ordered.group(2))
            i += 1
            continue
        if stripped.startswith("- "):
            add_list_item(document, "•", stripped[2:].strip(), bullet=True)
            i += 1
            continue

        add_body_paragraph(document, stripped)
        i += 1

    document.core_properties.title = "模块 4 实验报告：利用眼底血管解剖结构定位关键点"
    document.core_properties.subject = "FIRE / VISTEL 结构关键点检索"
    document.core_properties.author = "模块 4"
    document.save(OUTPUT)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    build()
