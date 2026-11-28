"""Export report/REPORT.md directly into a clean 4-page PDF (report/QHorizon_2026_Report.pdf).

Features:
  - Centered academic masthead & refined slate-indigo palette
  - Single consistent sans-serif family (Arial) with restrained bolding
  - Generous vertical padding and full-width zoom-free 2-panel figures
  - Unicode TrueType fonts + backtick-safe Markdown table parser

Run:
    /tmp/pdf_build_venv/bin/python report/export_pdf.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import re
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = REPO_ROOT / "report" / "REPORT.md"
OUT_PDF = REPO_ROOT / "report" / "QHorizon_2026_Report.pdf"

# --------------------------------------------------------------------------- #
# Tunable Layout Constants (A4, 4-page competition target, spacious & legible)
# --------------------------------------------------------------------------- #
PAGE_W, PAGE_H = A4
MARGIN_X = 28.0
MARGIN_TOP = 21.0
MARGIN_BOT = 25.0
CONTENT_W = PAGE_W - 2.0 * MARGIN_X  # 539.28 pt

BODY_SIZE = 8.15
BODY_LEADING = 11.05
TABLE_FONT_SIZE = 7.2
TABLE_LEADING = 9.1
SINGLE_FIG_MAX_H = 176.0
PAIRED_FIG_MAX_H = 166.0

# Harmonious Academic Palette (Slate-Indigo + Steel Accent on clean white)
C_PRIMARY = colors.HexColor("#1E3A5F")
C_ACCENT = colors.HexColor("#3B6E8C")
C_INK = colors.HexColor("#111827")
C_TEXT = colors.HexColor("#1F2937")
C_MUTED = colors.HexColor("#4B5563")
C_LINK = colors.HexColor("#1D4ED8")
C_BORDER = colors.HexColor("#D1D5DB")
C_BG_TINT = colors.HexColor("#F4F7FA")

FONTS_DIR = Path("/System/Library/Fonts/Supplemental")


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("DocSans", str(FONTS_DIR / "Arial.ttf")))
    pdfmetrics.registerFont(TTFont("DocSans-Bold", str(FONTS_DIR / "Arial Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DocSans-Italic", str(FONTS_DIR / "Arial Italic.ttf")))
    pdfmetrics.registerFont(TTFont("DocSans-BoldItalic", str(FONTS_DIR / "Arial Bold Italic.ttf")))
    registerFontFamily(
        "DocSans",
        normal="DocSans",
        bold="DocSans-Bold",
        italic="DocSans-Italic",
        boldItalic="DocSans-BoldItalic",
    )


def md_inline_to_xml(text: str) -> str:
    """Convert inline Markdown cleanly using one consistent font family."""
    placeholders: list[str] = []

    def _stash(xml_snippet: str) -> str:
        idx = len(placeholders)
        placeholders.append(xml_snippet)
        return f"\x00PH{idx}\x00"

    def _link_repl(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2)
        inner = md_inline_to_xml(label)
        return _stash(f'<a href="{escape(url, quote=True)}" color="#1D4ED8">{inner}</a>')

    def _code_repl(match: re.Match[str]) -> str:
        # Render inline code in the same clean sans font so typography stays unified.
        return _stash(escape(match.group(1)))

    s = re.sub(r"`([^`]+)`", _code_repl, text)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_repl, s)

    s = escape(s)
    s = s.replace("-&gt;", "→").replace("&lt;=", "≤").replace("&gt;=", "≥")

    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", s)

    for idx, snippet in enumerate(placeholders):
        s = s.replace(f"\x00PH{idx}\x00", snippet)
    return s


def build_styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            "MastheadTitle",
            fontName="DocSans-Bold",
            fontSize=14.2,
            leading=17.2,
            textColor=C_PRIMARY,
            alignment=TA_CENTER,
            spaceAfter=2.5,
        ),
        "subtitle": ParagraphStyle(
            "MastheadSubtitle",
            fontName="DocSans-Italic",
            fontSize=9.1,
            leading=11.8,
            textColor=C_ACCENT,
            alignment=TA_CENTER,
            spaceAfter=4.0,
        ),
        "meta": ParagraphStyle(
            "MastheadMeta",
            fontName="DocSans",
            fontSize=7.9,
            leading=10.5,
            textColor=C_MUTED,
            alignment=TA_CENTER,
            spaceAfter=1.2,
        ),
        "callout": ParagraphStyle(
            "Callout",
            fontName="DocSans",
            fontSize=8.0,
            leading=10.8,
            textColor=C_TEXT,
            alignment=TA_JUSTIFY,
        ),
        "h2": ParagraphStyle(
            "H2",
            fontName="DocSans-Bold",
            fontSize=10.3,
            leading=12.8,
            textColor=C_PRIMARY,
            spaceBefore=7.2,
            spaceAfter=2.8,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3",
            fontName="DocSans-Bold",
            fontSize=8.9,
            leading=11.2,
            textColor=C_ACCENT,
            spaceBefore=5.0,
            spaceAfter=2.2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="DocSans",
            fontSize=BODY_SIZE,
            leading=BODY_LEADING,
            textColor=C_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=4.4,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            fontName="DocSans",
            fontSize=BODY_SIZE,
            leading=BODY_LEADING,
            textColor=C_TEXT,
            alignment=TA_JUSTIFY,
            leftIndent=11,
            firstLineIndent=-7,
            spaceAfter=3.1,
        ),
        "tbl_hdr": ParagraphStyle(
            "TblHdr",
            fontName="DocSans-Bold",
            fontSize=TABLE_FONT_SIZE,
            leading=TABLE_LEADING,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "tbl_cell": ParagraphStyle(
            "TblCell",
            fontName="DocSans",
            fontSize=TABLE_FONT_SIZE,
            leading=TABLE_LEADING,
            textColor=C_TEXT,
            alignment=TA_LEFT,
        ),
        "caption": ParagraphStyle(
            "Caption",
            fontName="DocSans-Italic",
            fontSize=7.2,
            leading=9.0,
            textColor=C_MUTED,
            alignment=TA_CENTER,
            spaceBefore=2.2,
            spaceAfter=4.8,
        ),
    }


class FooterCanvas(canvas.Canvas):
    """Two-pass canvas drawing a crisp academic page footer."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages: int) -> None:
        self.saveState()
        self.setStrokeColor(C_BORDER)
        self.setLineWidth(0.5)
        y_line = MARGIN_BOT - 9.0
        self.line(MARGIN_X, y_line, PAGE_W - MARGIN_X, y_line)
        self.setFont("DocSans", 7.3)
        self.setFillColor(C_MUTED)
        self.drawString(
            MARGIN_X,
            MARGIN_BOT - 18.5,
            "Q//Horizon 2026 · Quantum vs. Classical Benchmark on Pima Indians Diabetes",
        )
        self.drawRightString(
            PAGE_W - MARGIN_X,
            MARGIN_BOT - 18.5,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


def _scaled_image(rel_path: str, max_w: float, max_h: float) -> Image:
    img_path = (REPORT_MD.parent / rel_path).resolve()
    with PILImage.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / float(h_px)
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    return Image(str(img_path), width=w, height=h)


def _build_table(lines: list[str], styles: dict[str, ParagraphStyle]) -> KeepTogether:
    def _split_row(line: str) -> list[str]:
        stripped = line.strip().strip("|")
        cells: list[str] = []
        buf: list[str] = []
        in_code = False
        for ch in stripped:
            if ch == "`":
                in_code = not in_code
                buf.append(ch)
            elif ch == "|" and not in_code:
                cells.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        cells.append("".join(buf).strip())
        return cells

    headers = _split_row(lines[0])
    align_tokens = _split_row(lines[1]) if len(lines) > 1 else []
    body_rows = [_split_row(ln) for ln in lines[2:]]
    n_cols = len(headers)

    alignments: list[int] = []
    for col_i in range(n_cols):
        tok = align_tokens[col_i] if col_i < len(align_tokens) else ""
        if tok.startswith(":") and tok.endswith(":"):
            alignments.append(TA_CENTER)
        elif tok.endswith(":"):
            alignments.append(TA_CENTER)
        else:
            alignments.append(TA_LEFT)

    def _plain_len(txt: str) -> int:
        clean = re.sub(r"[`*]", "", txt)
        clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
        return max(4, len(clean))

    max_lens = [_plain_len(h) for h in headers]
    for row in body_rows:
        for idx in range(min(n_cols, len(row))):
            max_lens[idx] = max(max_lens[idx], min(44, _plain_len(row[idx])))

    weights = [max(4.0, val ** 0.72) for val in max_lens]
    total_w = sum(weights)
    col_widths = [CONTENT_W * (w / total_w) for w in weights]

    table_data: list[list[Paragraph]] = [
        [
            Paragraph(
                md_inline_to_xml(h),
                ParagraphStyle(f"TH_{i}", parent=styles["tbl_hdr"], alignment=alignments[i]),
            )
            for i, h in enumerate(headers)
        ]
    ]
    for row in body_rows:
        table_data.append(
            [
                Paragraph(
                    md_inline_to_xml(row[i] if i < len(row) else ""),
                    ParagraphStyle(f"TD_{i}", parent=styles["tbl_cell"], alignment=alignments[i]),
                )
                for i in range(n_cols)
            ]
        )

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), C_PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_BG_TINT]),
                ("LINEABOVE", (0, 0), (-1, 0), 0.9, C_PRIMARY),
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, C_PRIMARY),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, C_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5.0),
                ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ]
        )
    )
    return KeepTogether([Spacer(1, 2.0), tbl, Spacer(1, 5.0)])


def parse_markdown_to_flowables(md_text: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    lines = md_text.splitlines()
    flowables: list[Any] = []
    i = 0
    n = len(lines)

    # 1. Centered Academic Masthead (before first '---')
    banner_lines: list[str] = []
    while i < n and lines[i].strip() != "---":
        if lines[i].strip():
            banner_lines.append(lines[i].strip())
        i += 1
    if i < n and lines[i].strip() == "---":
        i += 1

    if banner_lines:
        flowables.append(HRFlowable(width="100%", thickness=2.0, color=C_PRIMARY, spaceBefore=0, spaceAfter=5))
        for ln in banner_lines:
            if ln.startswith("# "):
                flowables.append(Paragraph(md_inline_to_xml(ln[2:].strip()), styles["title"]))
            elif ln.startswith("### "):
                flowables.append(Paragraph(md_inline_to_xml(ln[4:].strip()), styles["subtitle"]))
            else:
                flowables.append(Paragraph(md_inline_to_xml(ln), styles["meta"]))
        flowables.append(HRFlowable(width="100%", thickness=0.7, color=C_BORDER, spaceBefore=4, spaceAfter=6.5))

    img_pattern = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
    bullet_pattern = re.compile(r"^\s*[-*]\s+(.+)$")
    num_pattern = re.compile(r"^\s*(\d+\.)\s+(.+)$")

    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_tbl = Table(
                [[Paragraph(md_inline_to_xml(" ".join(q_lines)), styles["callout"])]],
                colWidths=[CONTENT_W],
            )
            q_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), C_BG_TINT),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.8, C_PRIMARY),
                        ("LEFTPADDING", (0, 0), (-1, -1), 9),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            flowables.append(q_tbl)
            flowables.append(Spacer(1, 6.5))
            continue

        if stripped.startswith("## "):
            flowables.append(Paragraph(md_inline_to_xml(stripped[3:].strip()), styles["h2"]))
            i += 1
            continue

        if stripped.startswith("### "):
            flowables.append(Paragraph(md_inline_to_xml(stripped[4:].strip()), styles["h3"]))
            i += 1
            continue

        m_img = img_pattern.match(stripped)
        if m_img:
            alt1, path1 = m_img.group(1), m_img.group(2)
            # Keep an immediately preceding H2/H3 heading glued to the figure so headings never orphan.
            leading_headings: list[Any] = []
            while flowables and isinstance(flowables[-1], Paragraph) and flowables[-1].style.name in ("H2", "H3"):
                leading_headings.insert(0, flowables.pop())

            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            m_next = img_pattern.match(lines[j].strip()) if j < n else None
            if m_next:
                alt2, path2 = m_next.group(1), m_next.group(2)
                col_w = CONTENT_W * 0.492
                im1 = _scaled_image(path1, max_w=col_w, max_h=PAIRED_FIG_MAX_H)
                im2 = _scaled_image(path2, max_w=col_w, max_h=PAIRED_FIG_MAX_H)
                fig_tbl = Table(
                    [
                        [im1, im2],
                        [
                            Paragraph(md_inline_to_xml(alt1), styles["caption"]),
                            Paragraph(md_inline_to_xml(alt2), styles["caption"]),
                        ],
                    ],
                    colWidths=[CONTENT_W * 0.5, CONTENT_W * 0.5],
                )
                fig_tbl.setStyle(
                    TableStyle(
                        [
                            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 3),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                            ("TOPPADDING", (0, 0), (-1, -1), 2),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                        ]
                    )
                )
                flowables.append(KeepTogether([*leading_headings, Spacer(1, 3.0), fig_tbl, Spacer(1, 3.5)]))
                i = j + 1
            else:
                im = _scaled_image(path1, max_w=CONTENT_W, max_h=SINGLE_FIG_MAX_H)
                im.hAlign = "CENTER"
                flowables.append(
                    KeepTogether([*leading_headings, Spacer(1, 3.5), im, Paragraph(md_inline_to_xml(alt1), styles["caption"])])
                )
                i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and "---" in lines[i + 1]:
            tbl_lines: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            flowables.append(_build_table(tbl_lines, styles))
            continue

        m_bul = bullet_pattern.match(raw)
        if m_bul:
            flowables.append(Paragraph(f"• {md_inline_to_xml(m_bul.group(1))}", styles["bullet"]))
            i += 1
            continue

        m_num = num_pattern.match(raw)
        if m_num:
            flowables.append(
                Paragraph(
                    f"<b>{escape(m_num.group(1))}</b> {md_inline_to_xml(m_num.group(2))}",
                    styles["bullet"],
                )
            )
            i += 1
            continue

        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith(("#", ">", "|"))
                or img_pattern.match(nxt)
                or bullet_pattern.match(lines[i])
                or num_pattern.match(lines[i])
            ):
                break
            p_lines.append(nxt)
            i += 1
        flowables.append(Paragraph(md_inline_to_xml(" ".join(p_lines)), styles["body"]))

    return flowables


def export_report_pdf(md_path: Path = REPORT_MD, out_pdf: Path = OUT_PDF) -> Path:
    register_fonts()
    styles = build_styles()
    md_text = md_path.read_text(encoding="utf-8")
    flowables = parse_markdown_to_flowables(md_text, styles)

    doc = BaseDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOT,
        title="Q//Horizon 2026 Competition Report",
        author="Mohamed Greida, Hamza Mohamed, Khaled Dawoud, Yousef Khater",
    )
    frame = Frame(
        MARGIN_X,
        MARGIN_BOT,
        CONTENT_W,
        PAGE_H - MARGIN_TOP - MARGIN_BOT,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="main_frame",
    )
    doc.addPageTemplates([PageTemplate(id="ReportPage", frames=[frame])])
    doc.build(flowables, canvasmaker=FooterCanvas)
    return out_pdf


if __name__ == "__main__":
    pdf_file = export_report_pdf()
    print(f"Exported PDF: {pdf_file}")
