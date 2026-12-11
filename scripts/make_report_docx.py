"""Конвертер REPORT.md -> DOCX (для сдачи отчёта в Word).

Поддерживает заголовки, абзацы (с переносами строк из markdown), **жирный** и
`код`, списки, таблицы, цитаты, блоки кода и формулы ``$$ ... $$``
(переводятся в читаемую линейную запись).

Запуск:
    python scripts/make_report_docx.py
    python scripts/make_report_docx.py --md REPORT.md --out "Отчёт ЛР8 вариант 7.docx"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT = "Times New Roman"
CODE_FONT = "Consolas"

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\$[^$\n]+\$|\*[^*\n]+\*)")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)

MATH_REPLACEMENTS = [
    (r"\\text\{([^{}]*)\}", r"\1"),
    (r"\\mathrm\{([^{}]*)\}", r"\1"),
    (r"\\mathrel\{([^{}]*)\}", r"\1"),
    (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1) / (\2)"),
    (r"\\left", ""),
    (r"\\right", ""),
    (r"\\cdot", " · "),
    (r"\\times", " × "),
    (r"\\cap", " ∩ "),
    (r"\\cup", " ∪ "),
    (r"\\setminus", " \\ "),
    (r"\\infty", "∞"),
    (r"\\in(?![a-zA-Z])", " ∈ "),
    (r"\\sum(?![a-zA-Z])", "Σ"),
    (r"\\max(?![a-zA-Z])", "max"),
    (r"\\min(?![a-zA-Z])", "min"),
    (r"\\log(?![a-zA-Z])", "log"),
    (r"\\qquad", "   "),
    (r"\\,", " "),
    (r"\\;", " "),
    (r"\\!", ""),
    (r"\\\{", "{"),
    (r"\\\}", "}"),
    (r"\\_", "_"),
    (r"\\%", "%"),
]


def math_to_text(formula: str) -> str:
    """Приблизительный перевод LaTeX-формулы в линейную запись."""
    text = formula.strip().strip("$").strip()
    for pattern, repl in MATH_REPLACEMENTS:
        text = re.sub(pattern, repl, text)
    text = text.replace("^{", "^").replace("_{", "_")
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _set_font(run, name: str = BODY_FONT, size: float | None = None,
              bold: bool = False, italic: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size:
        run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def _add_rich(paragraph, text: str, size: float = 12.0) -> None:
    text = text.replace("⚠️", "ВНИМАНИЕ:")
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            _set_font(paragraph.add_run(part[2:-2]), size=size, bold=True)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            _set_font(paragraph.add_run(part[1:-1]), CODE_FONT, size=size - 1)
        elif part.startswith("$") and part.endswith("$") and len(part) > 2:
            _set_font(paragraph.add_run(math_to_text(part)), size=size, italic=True)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            _set_font(paragraph.add_run(part[1:-1]), size=size, italic=True)
        else:
            _set_font(paragraph.add_run(part), size=size)


# --------------------------------------------------------------------------- #
# оформление документа
# --------------------------------------------------------------------------- #
def _style_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    fmt = normal.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    fmt.space_after = Pt(4)
    fmt.first_line_indent = Cm(1.25)
    fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, before, after in (
        ("Heading 1", 16, 18, 10),
        ("Heading 2", 14, 14, 8),
        ("Heading 3", 13, 12, 6),
    ):
        style = doc.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x1B, 0x1F, 0x24)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.first_line_indent = Cm(0)
        style.paragraph_format.keep_with_next = True


def _page_setup(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)


def _add_table(doc: Document, rows: list[list[str]]) -> None:
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for col, text in enumerate(header):
        paragraph = table.cell(0, col).paragraphs[0]
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _add_rich(paragraph, text, size=8.5)
        for run in paragraph.runs:
            run.bold = True

    for row_idx, row in enumerate(body, start=1):
        for col in range(len(header)):
            text = row[col] if col < len(row) else ""
            paragraph = table.cell(row_idx, col).paragraphs[0]
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            _add_rich(paragraph, text, size=8.5)

    # ширины колонок пропорционально типичной длине текста
    lengths = []
    for col in range(len(header)):
        cells = [header[col]] + [row[col] for row in body if col < len(row)]
        need = max([len(header[col]) * 1.3] + [len(str(c)) for c in cells])
        lengths.append(max(need, 4))
    total = sum(lengths) or 1
    available = 16.3  # см: ширина полосы набора
    table.autofit = False
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    table._tbl.tblPr.append(layout)
    for col, length in enumerate(lengths):
        width = Cm(max(2.0, available * length / total))
        table.columns[col].width = width  # tblGrid — решающий для fixed layout
        for row in table.rows:
            row.cells[col].width = width

    # компактные внутренние отступы ячеек, чтобы не переносились заголовки
    for row in table.rows:
        for cell in row.cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for tag, value in (("w:top", 30), ("w:left", 60),
                               ("w:bottom", 30), ("w:right", 60)):
                node = OxmlElement(tag)
                node.set(qn("w:w"), str(value))
                node.set(qn("w:type"), "dxa")
                margins.append(node)
            tc_pr.append(margins)

    # строки не разрываются между страницами, шапка повторяется
    for idx, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        if idx == 0:
            header_flag = OxmlElement("w:tblHeader")
            tr_pr.append(header_flag)

    doc.add_paragraph()


def _add_cover(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(p.add_run("СИСТЕМЫ ИСКУССТВЕННОГО ИНТЕЛЛЕКТА"), size=18, bold=True)

    for text, size in (
        ("Лабораторная работа № 8", 14),
        ("Разработка рекомендательного сервиса товаров интернет-магазина", 14),
        ("Вариант 7 — временной decay (свежесть событий)", 13),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_font(p.add_run(text), size=size)

    for _ in range(6):
        doc.add_paragraph()

    for line in (
        "Выполнил(а): ______________________________",
        "Группа: ______________________________",
        "Проверил(а): ______________________________",
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _set_font(p.add_run(line), size=12)

    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(p.add_run("2026"), size=12)
    doc.add_page_break()


# --------------------------------------------------------------------------- #
# парсер markdown
# --------------------------------------------------------------------------- #
def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_separator(line: str) -> bool:
    return bool(re.fullmatch(r"\|?[\s:|-]+\|?", line.strip())) and "-" in line


def convert(md_path: Path, out_path: Path, cover: bool = True) -> Path:
    raw_text = Path(md_path).read_text(encoding="utf-8")
    raw_text = HTML_COMMENT.sub("", raw_text)
    lines = raw_text.splitlines()

    start = 0
    if cover:  # пропускаем титульный блок markdown (заголовок + подзаголовок)
        for idx, line in enumerate(lines):
            if line.strip() == "---":
                start = idx + 1
                break

    doc = Document()
    _style_document(doc)
    _page_setup(doc)
    if cover:
        _add_cover(doc)

    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        text = " ".join(part.strip() for part in buffer if part.strip())
        buffer = []
        if not text:
            return
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _add_rich(paragraph, text, size=12)

    i = start
    n = len(lines)
    in_code = False
    list_paragraph = None  # абзац последнего пункта списка (для «висячих» строк)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        indented = bool(line[:1].isspace()) and bool(stripped)

        # продолжение пункта списка (в markdown перенос строки с отступом)
        if list_paragraph is not None and indented and not in_code and not stripped.startswith("```"):
            _add_rich(list_paragraph, " " + stripped, size=12)
            i += 1
            continue

        if stripped.startswith("```"):
            flush()
            list_paragraph = None
            in_code = not in_code
            i += 1
            if not in_code:
                doc.add_paragraph()
            continue

        if in_code:
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            _set_font(paragraph.add_run(line), CODE_FONT, 9)
            i += 1
            continue

        if stripped.startswith("$$"):
            flush()
            list_paragraph = None
            parts = [stripped]
            if not (stripped.endswith("$$") and len(stripped) > 4):
                i += 1
                while i < n and "$$" not in lines[i]:
                    parts.append(lines[i].strip())
                    i += 1
                if i < n:
                    parts.append(lines[i].strip())
            formula = " ".join(parts).strip("$").strip()
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Cm(0)
            _set_font(paragraph.add_run(math_to_text(formula)), "Cambria Math", 11.5, italic=True)
            i += 1
            continue

        if re.fullmatch(r"-{3,}", stripped) or not stripped:
            flush()
            list_paragraph = None
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and _is_separator(lines[i + 1]):
            flush()
            list_paragraph = None
            rows = [_split_row(stripped)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i].strip()))
                i += 1
            _add_table(doc, rows)
            continue

        if stripped.startswith("#"):
            flush()
            list_paragraph = None
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1:
                paragraph = doc.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.first_line_indent = Cm(0)
                _set_font(paragraph.add_run(text), size=16, bold=True)
                paragraph.paragraph_format.space_after = Pt(10)
            else:
                doc.add_heading(text, level=min(level - 1, 3))
            i += 1
            continue

        if stripped.startswith(">"):
            flush()
            list_paragraph = None
            text = stripped.lstrip(">").strip()
            if text:
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(1.0)
                paragraph.paragraph_format.first_line_indent = Cm(0)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _add_rich(paragraph, text, size=11)
                for run in paragraph.runs:
                    run.italic = True
            i += 1
            continue

        bullet = re.match(r"^[\*\-]\s+(.*)$", stripped)
        numbered = re.match(r"^(\d+)[.)]\s+(.*)$", stripped)
        if bullet or numbered:
            flush()
            if bullet:
                paragraph = doc.add_paragraph(style="List Bullet")
                paragraph.paragraph_format.first_line_indent = Cm(0)
                _add_rich(paragraph, bullet.group(1), size=12)
            else:
                # нумерацию берём из markdown: она перезапускается в каждом разделе
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(1.0)
                paragraph.paragraph_format.first_line_indent = Cm(-0.6)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                _add_rich(paragraph, f"{numbered.group(1)}. {numbered.group(2)}", size=12)
            paragraph.paragraph_format.space_after = Pt(2)
            list_paragraph = paragraph
            i += 1
            continue

        list_paragraph = None
        buffer.append(stripped)
        i += 1

    flush()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="REPORT.md -> DOCX")
    parser.add_argument("--md", default="REPORT.md")
    parser.add_argument("--out", default="Отчёт_ЛР8_вариант7.docx")
    parser.add_argument("--no-cover", action="store_true", help="без титульного листа")
    args = parser.parse_args()
    path = convert(Path(args.md), Path(args.out), cover=not args.no_cover)
    print(f"Готово: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
