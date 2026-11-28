"""Generate a minimalist, editorial academic 9-slide 16:9 presentation PDF.

Design principles:
  - Pure white 16:9 canvas (960 x 540 pt) with generous 48 pt margins
  - Single primary structural accent (#1B365D academic navy) + neutral #DCE2EA hairlines
  - Zero rounded SaaS boxes around figures or text columns
  - Auto-wrapped Paragraph text everywhere to guarantee zero clipping or overlap

Run:
    /tmp/pdf_build_venv/bin/python report/export_slides.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figures"
OUT_PDF = REPO_ROOT / "report" / "QHorizon_2026_Slides.pdf"
FONTS_DIR = Path("/System/Library/Fonts/Supplemental")

W, H = 960.0, 540.0
PAD_X = 48.0
INNER_W = W - 2.0 * PAD_X  # 864 pt
TOTAL_SLIDES = 9

# Restrained academic palette
C_NAVY = colors.HexColor("#1B365D")
C_INK = colors.HexColor("#111827")
C_TEXT = colors.HexColor("#1F2937")
C_MUTED = colors.HexColor("#64748B")
C_HAIR = colors.HexColor("#DCE2EA")
C_TINT = colors.HexColor("#F4F6F9")

# Data-series tones (used only to echo plot curves cleanly)
C_SLATE = colors.HexColor("#475569")
C_INDIGO = colors.HexColor("#6D28D9")
C_TEAL = colors.HexColor("#0E7C7B")
C_CRIMSON = colors.HexColor("#B91C1C")
C_BLUE = colors.HexColor("#2563EB")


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


def draw_para(
    c: canvas.Canvas,
    html_text: str,
    x: float,
    y_top: float,
    w: float,
    font: str = "DocSans",
    size: float = 11.0,
    leading: float = 15.0,
    color: colors.Color = C_TEXT,
    align: int = TA_LEFT,
) -> float:
    """Wrap and draw rich text anchored at top-left (x, y_top); returns height."""
    style = ParagraphStyle(
        "SlidePara",
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=color,
        alignment=align,
    )
    p = Paragraph(html_text, style)
    _, h = p.wrap(w, H)
    p.drawOn(c, x, y_top - h)
    return h


def hline(c: canvas.Canvas, x1: float, x2: float, y: float, col: colors.Color = C_HAIR, lw: float = 0.75) -> None:
    c.saveState()
    c.setStrokeColor(col)
    c.setLineWidth(lw)
    c.line(x1, y, x2, y)
    c.restoreState()


def vline(c: canvas.Canvas, x: float, y1: float, y2: float, col: colors.Color = C_HAIR, lw: float = 0.75) -> None:
    c.saveState()
    c.setStrokeColor(col)
    c.setLineWidth(lw)
    c.line(x, y1, x, y2)
    c.restoreState()


def draw_scaled_image(
    c: canvas.Canvas,
    path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> tuple[float, float, float, float]:
    """Draw PNG centered inside (box_x, box_y, box_w, box_h) preserving aspect ratio."""
    with PILImage.open(path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    w = box_w
    h = w / aspect
    if h > box_h:
        h = box_h
        w = h * aspect
    dx = box_x + (box_w - w) * 0.5
    dy = box_y + (box_h - h) * 0.5
    c.drawImage(ImageReader(str(path)), dx, dy, width=w, height=h, mask="auto")
    return dx, dy, w, h


def draw_chrome(c: canvas.Canvas, idx: int, section: str, headline: str) -> None:
    """Calm editorial slide header and minimal footer."""
    c.saveState()
    c.setFillColor(colors.white)
    c.rect(0, 0, W, H, stroke=0, fill=1)

    c.setFont("DocSans", 9.8)
    c.setFillColor(C_MUTED)
    c.drawString(PAD_X, H - 30.0, section)

    draw_para(
        c,
        headline,
        PAD_X,
        H - 38.0,
        INNER_W,
        font="DocSans-Bold",
        size=21.0,
        leading=25.0,
        color=C_INK,
    )
    hline(c, PAD_X, W - PAD_X, H - 72.0, col=C_HAIR, lw=0.8)

    # Minimal footer
    hline(c, PAD_X, W - PAD_X, 30.0, col=C_HAIR, lw=0.6)
    c.setFont("DocSans", 8.5)
    c.setFillColor(C_MUTED)
    c.drawString(PAD_X, 14.0, "Q//Horizon 2026  ·  Quantum vs. Classical Classification on Pima Indians Diabetes")
    c.drawRightString(W - PAD_X, 14.0, f"{idx} / {TOTAL_SLIDES}")
    c.restoreState()


def slide_1_cover(c: canvas.Canvas) -> None:
    """Slide 1: Quiet Editorial Light Title Slide."""
    c.saveState()
    c.setFillColor(colors.white)
    c.rect(0, 0, W, H, stroke=0, fill=1)

    # Single authoritative navy vertical rule on the left of title block
    c.setFillColor(C_NAVY)
    c.rect(PAD_X, 198.0, 3.5, 250.0, stroke=0, fill=1)

    tx = PAD_X + 24.0
    tw = INNER_W - 24.0

    c.setFont("DocSans", 11.0)
    c.setFillColor(C_MUTED)
    c.drawString(tx, 434.0, "Q//HORIZON 2026   ·   THE AMERICAN UNIVERSITY IN CAIRO   ·   AFRETEC NETWORK")

    draw_para(
        c,
        "Can Quantum Classifiers Earn Their Keep<br/>on Clinical Data?",
        tx,
        406.0,
        tw,
        font="DocSans-Bold",
        size=33.0,
        leading=40.0,
        color=C_INK,
    )

    draw_para(
        c,
        "A Fair Benchmark of Quantum Kernels and Variational Circuits on Pima Indians Diabetes",
        tx,
        304.0,
        tw - 40.0,
        font="DocSans-Italic",
        size=15.5,
        leading=21.0,
        color=C_SLATE,
    )

    hline(c, tx, tx + 110.0, 260.0, col=C_NAVY, lw=1.6)

    c.setFont("DocSans-Bold", 13.0)
    c.setFillColor(C_NAVY)
    c.drawString(tx, 232.0, "Mohamed Greida   ·   Hamza Mohamed   ·   Khaled Dawoud   ·   Yousef Khater")

    c.setFont("DocSans", 11.0)
    c.setFillColor(C_MUTED)
    c.drawString(tx, 208.0, "Code & reproducibility: github.com/KhDawoud/Quantum")

    # Bottom clean typographic summary separated solely by thin vertical hairlines
    hline(c, PAD_X, W - PAD_X, 146.0, col=C_HAIR, lw=0.8)
    metrics = [
        ("768 Patients", "8 clinical features mapped to 8 qubits"),
        ("25 Stratified Splits", "Train-only pipeline with zero test leakage"),
        ("4 + 2 Models", "Main ZZ track plus Angle follow-ups"),
        ("6 Experiments", "Encoding, scaling, depth, wiring & moons"),
    ]
    col_w = INNER_W / 4.0
    for i, (head, desc) in enumerate(metrics):
        cx = PAD_X + i * col_w
        if i > 0:
            vline(c, cx, 72.0, 128.0, col=C_HAIR, lw=0.75)
        ox = cx + (16.0 if i > 0 else 0.0)
        c.setFont("DocSans-Bold", 15.0)
        c.setFillColor(C_NAVY)
        c.drawString(ox, 110.0, head)
        draw_para(c, desc, ox, 98.0, col_w - 28.0, size=9.8, leading=13.5, color=C_MUTED)
    c.restoreState()


def slide_2_problem_and_protocol(c: canvas.Canvas) -> None:
    """Slide 2: Dataset, Baseline Floors & Zero-Leakage Protocol."""
    draw_chrome(c, 2, "Problem & Protocol", "One Real Clinical Dataset, Strict Zero-Leakage Rules")

    left_w = 394.0
    div_x = PAD_X + left_w + 26.0
    right_x = div_x + 26.0
    right_w = W - PAD_X - right_x

    # Left Column: Dataset & Floor Graphic
    c.setFont("DocSans-Bold", 13.5)
    c.setFillColor(C_NAVY)
    c.drawString(PAD_X, 444.0, "Pima Indians Diabetes (OpenML ID 37)")

    draw_para(
        c,
        "Selected from <b>10 public datasets</b> as the sole candidate meeting all structural criteria: 400 to 1,500 rows, 4 to 10 features, minimal duplicates, and signal above chance.",
        PAD_X,
        430.0,
        left_w,
        size=10.5,
        leading=14.8,
        color=C_TEXT,
    )

    # Clean 3-stat typographic strip
    hline(c, PAD_X, PAD_X + left_w, 372.0, col=C_HAIR, lw=0.7)
    stats = [("768", "Patients"), ("8", "Features (= 8 Qubits)"), ("34.9%", "Positive Rate")]
    sw = left_w / 3.0
    for k, (val, lbl) in enumerate(stats):
        sx = PAD_X + k * sw
        if k > 0:
            vline(c, sx, 314.0, 360.0, col=C_HAIR, lw=0.7)
        ox = sx + (14.0 if k > 0 else 0.0)
        c.setFont("DocSans-Bold", 19.0)
        c.setFillColor(C_NAVY)
        c.drawString(ox, 338.0, val)
        draw_para(c, lbl, ox, 330.0, sw - 20.0, size=9.4, leading=12.0, color=C_MUTED)
    hline(c, PAD_X, PAD_X + left_w, 304.0, col=C_HAIR, lw=0.7)

    # Clean minimal horizontal bars for Always-Negative Floor
    c.setFont("DocSans-Bold", 11.2)
    c.setFillColor(C_INK)
    c.drawString(PAD_X, 276.0, "Always-Negative Baseline Floors")

    bar_w = left_w - 58.0
    for idx_b, (lbl, pct, col) in enumerate(
        [("Raw accuracy floor (65.1% healthy)", 65.1, C_CRIMSON), ("Balanced accuracy floor (target metric)", 50.0, C_SLATE)]
    ):
        by = 232.0 - idx_b * 46.0
        c.setFont("DocSans", 9.8)
        c.setFillColor(C_TEXT)
        c.drawString(PAD_X, by + 16.0, lbl)
        c.setFillColor(C_TINT)
        c.rect(PAD_X, by, bar_w, 9.0, stroke=0, fill=1)
        c.setFillColor(col)
        c.rect(PAD_X, by, bar_w * (pct / 100.0), 9.0, stroke=0, fill=1)
        c.setFont("DocSans-Bold", 10.5)
        c.drawString(PAD_X + bar_w + 10.0, by, f"{pct:.1f}%")

    draw_para(
        c,
        "<b>Screening note:</b> Pre-pipeline RBF scored 76.5% vs. LogReg 77.1%; our nonlinear filter was relaxed transparently.",
        PAD_X,
        152.0,
        left_w,
        font="DocSans-Italic",
        size=9.3,
        leading=13.0,
        color=C_MUTED,
    )

    vline(c, div_x, 108.0, 454.0, col=C_HAIR, lw=0.8)

    # Right Column: Clean Numbered Pipeline
    c.setFont("DocSans-Bold", 13.5)
    c.setFillColor(C_NAVY)
    c.drawString(right_x, 444.0, "Zero-Leakage Shared Pipeline (Training Folds Only)")

    steps = [
        ("01", "Hidden Zeros to NaN", "Mark 0 as missing in glucose, BP, skin, insulin, and BMI; keep 0 pregnancies."),
        ("02", "Median Imputation", "Fill missing values using training medians so outliers do not skew features."),
        ("03", "Percentile Clipping", "Clip each feature to its training 1st–99th percentile bounds."),
        ("04", "[0, pi] Rescaling", "Rescale and clamp inputs into [0, pi] equally for classical and quantum models."),
        ("05", "Inner 3-Fold Tuning", "GridSearchCV maximizes balanced accuracy with fixed class weights."),
    ]
    y_cur = 414.0
    for idx_s, (num_s, title_s, desc_s) in enumerate(steps):
        c.setFont("DocSans-Bold", 11.5)
        c.setFillColor(C_TEAL)
        c.drawString(right_x, y_cur, num_s)
        c.setFont("DocSans-Bold", 11.2)
        c.setFillColor(C_INK)
        c.drawString(right_x + 28.0, y_cur, title_s)
        h_d = draw_para(
            c,
            desc_s,
            right_x + 28.0,
            y_cur - 6.0,
            right_w - 30.0,
            size=9.7,
            leading=13.0,
            color=C_MUTED,
        )
        step_bot = y_cur - 6.0 - h_d
        if idx_s < len(steps) - 1:
            hline(c, right_x + 28.0, W - PAD_X, step_bot - 8.0, col=C_HAIR, lw=0.5)
        y_cur = step_bot - 22.0

    # Quiet light-gray footer callout strip (zero dark neon blocks)
    c.setFillColor(C_TINT)
    c.rect(PAD_X, 50.0, INNER_W, 34.0, stroke=0, fill=1)
    c.setFillColor(C_NAVY)
    c.rect(PAD_X, 50.0, 3.0, 34.0, stroke=0, fill=1)
    draw_para(
        c,
        "25 Deterministic Stratified Splits (5×5 CV, Seed 42)   ·   Fixed Balanced Class Weights   ·   Nadeau-Bengio Paired Tests",
        PAD_X + 16.0,
        73.0,
        INNER_W - 24.0,
        font="DocSans-Bold",
        size=10.2,
        leading=13.0,
        color=C_NAVY,
        align=TA_CENTER,
    )


def slide_3_models(c: canvas.Canvas) -> None:
    """Slide 3: Clean Academic 4-Row Model Table (Zero Clipping)."""
    draw_chrome(c, 3, "Models & Quantum Design", "Two Classical Baselines vs. Two Quantum Architectures")

    col_w = [208.0, 342.0, 204.0, 110.0]
    col_x = [PAD_X]
    for w in col_w[:-1]:
        col_x.append(col_x[-1] + w)

    # Subtle table header band
    hdr_y, hdr_h = 416.0, 32.0
    c.setFillColor(C_TINT)
    c.rect(PAD_X, hdr_y, INNER_W, hdr_h, stroke=0, fill=1)
    hline(c, PAD_X, W - PAD_X, hdr_y + hdr_h, col=C_NAVY, lw=1.2)
    hline(c, PAD_X, W - PAD_X, hdr_y, col=C_HAIR, lw=0.8)

    headers = [("Model", TA_LEFT), ("Mechanism", TA_LEFT), ("Tuned Settings Grid", TA_LEFT), ("Time / Split", TA_RIGHT)]
    for i, (htxt, al) in enumerate(headers):
        pad_l = 14.0 if i == 0 else 10.0
        pad_r = 14.0 if i == 3 else 10.0
        draw_para(
            c,
            htxt,
            col_x[i] + pad_l,
            hdr_y + 23.0,
            col_w[i] - pad_l - pad_r,
            font="DocSans-Bold",
            size=10.2,
            leading=13.0,
            color=C_NAVY,
            align=al,
        )

    rows = [
        (
            "Logistic Regression",
            "Classical linear baseline",
            C_SLATE,
            "Fits a weighted sum across the 8 scaled clinical features and draws one flat hyperplane.",
            "LBFGS solver, L2 penalty; 8 C values (0.01 to 30.0).",
            "0.23 s",
        ),
        (
            "RBF SVM",
            "Classical smooth kernel",
            C_INDIGO,
            "Measures Gaussian pairwise similarity exp(-gamma ||x_i - x_j||^2) and solves a convex SVM.",
            "C in {1, 10} × gamma in {0.01, 0.1, 0.5, 1.0} (8 combos).",
            "0.22 s",
        ),
        (
            "Quantum Kernel SVM",
            "8-qubit ZZ / Angle overlap",
            C_TEAL,
            "Encodes each patient into an 8-qubit statevector (2-rep linear ZZ), forms exact overlap K_ij, and fits a convex SVM.",
            "C in {0.1..100} × gamma in {0.5, 1.0} (8 combos).",
            "0.83 s",
        ),
        (
            "Variational Classifier (VQC)",
            "8-qubit trainable ansatz",
            C_CRIMSON,
            "Passes ZZ-encoded states through 2 StronglyEntanglingLayers (48 dials), reads qubit-0 &lt;Z_0&gt;, and trains with Adam.",
            "lr in {0.02, 0.05} × epochs in {20, 40} (4 combos).",
            "366.4 s",
        ),
    ]

    row_h = 74.0
    for r_i, (name, sub, dot_col, mech, grid, tm) in enumerate(rows):
        ry = hdr_y - (r_i + 1) * row_h
        top_y = ry + row_h - 16.0

        # Small series marker dot matching chart palette
        c.setFillColor(dot_col)
        c.circle(col_x[0] + 18.0, top_y - 5.0, 4.2, stroke=0, fill=1)
        draw_para(c, f"<b>{name}</b>", col_x[0] + 30.0, top_y + 3.0, col_w[0] - 36.0, size=11.5, leading=14.5, color=C_INK)
        draw_para(c, sub, col_x[0] + 30.0, top_y - 16.0, col_w[0] - 36.0, size=9.4, leading=12.5, color=C_MUTED)

        draw_para(c, mech, col_x[1] + 10.0, top_y + 3.0, col_w[1] - 24.0, size=10.3, leading=14.2, color=C_TEXT)
        draw_para(c, grid, col_x[2] + 10.0, top_y + 3.0, col_w[2] - 20.0, size=10.0, leading=13.8, color=C_TEXT)
        draw_para(
            c,
            f"<b>{tm}</b>",
            col_x[3] + 6.0,
            top_y + 3.0,
            col_w[3] - 20.0,
            size=12.5,
            leading=15.0,
            color=dot_col,
            align=TA_RIGHT,
        )

        hline(c, PAD_X, W - PAD_X, ry, col=C_NAVY if r_i == len(rows) - 1 else C_HAIR, lw=1.0 if r_i == len(rows) - 1 else 0.7)

    draw_para(
        c,
        "Verification gate: Both quantum implementations passed independent 2-qubit hand-algebra checks (&lt; 1e-12) and finite-difference gradient checks (&lt; 1e-6).",
        PAD_X,
        88.0,
        INNER_W,
        font="DocSans-Italic",
        size=10.0,
        leading=13.5,
        color=C_MUTED,
        align=TA_CENTER,
    )


def draw_bottom_columns(c: canvas.Canvas, cols: list[tuple[str, str, str, colors.Color]]) -> None:
    """Shared clean borderless typographic takeaway strip below a full-width hero figure."""
    hline(c, PAD_X, W - PAD_X, 130.0, col=C_HAIR, lw=0.8)
    n = len(cols)
    cw = INNER_W / float(n)
    for i, (head, subhead, body, col) in enumerate(cols):
        cx = PAD_X + i * cw
        if i > 0:
            vline(c, cx, 46.0, 118.0, col=C_HAIR, lw=0.75)
        ox = cx + (16.0 if i > 0 else 0.0)
        uw = cw - (28.0 if i > 0 else 16.0)
        y_cur = 116.0
        if head:
            h1 = draw_para(c, f"<b>{head}</b>", ox, y_cur, uw, size=13.5, leading=16.0, color=col)
            y_cur -= h1 + 2.0
        if subhead:
            h2 = draw_para(c, f"<b>{subhead}</b>", ox, y_cur, uw, size=10.2, leading=13.2, color=C_INK)
            y_cur -= h2 + 2.0
        draw_para(c, body, ox, y_cur, uw, size=9.5, leading=12.6, color=C_MUTED)


def slide_4_main_benchmark(c: canvas.Canvas) -> None:
    """Slide 4: Borderless 25-Split Benchmark Figure."""
    draw_chrome(c, 4, "Main 25-Split Benchmark", "Quantum Kernel Ties Classical Models; ZZ VQC Trails at 1,600x Cost")
    draw_scaled_image(c, FIG_DIR / "report_main_benchmark.png", PAD_X, 142.0, INNER_W, 314.0)
    draw_bottom_columns(
        c,
        [
            ("74.0–75.0%", "3-Way Statistical Tie", "LogReg (74.2%), RBF (75.0%), and ZZ Kernel (74.0%); p >= 0.55, no significant difference found.", C_TEAL),
            ("63.1%  /  366 s", "ZZ VQC Lags Significantly", "11.1 pts below LogReg (p = 0.0002) while running roughly 1,600x slower per split.", C_CRIMSON),
            ("+7.5 pts  (70.6%)", "Angle Follow-Up Confirmation", "Angle RX lifted VQC cleanly (p = 0.016); Angle Kernel stayed tied with classical baselines.", C_BLUE),
        ],
    )


def slide_5_encoding(c: canvas.Canvas) -> None:
    """Slide 5: Borderless Encoding Diagnostics Figure."""
    draw_chrome(c, 5, "Experiment 3 · Data Encoding", "Removing Entanglement Had Opposite Effects Across Quantum Models")
    draw_scaled_image(c, FIG_DIR / "report_encoding_diagnostics.png", PAD_X, 142.0, INNER_W, 314.0)
    draw_bottom_columns(
        c,
        [
            (
                "",
                "VQC Recovered With Unentangled Angle RX (+8.5 pts / 5 splits)",
                "ZZ training loss flatlines near coin-flip ln(2) while Angle RX descends steadily and halves runtime. Wrap-around affects 0.9% of terms, pointing to ZZ landscape scrambling.",
                C_BLUE,
            ),
            (
                "",
                "Quantum Kernel Relied on Scaling (gamma = 0.5 Chosen 25/25)",
                "At gamma = 1.0, pairwise overlaps collapse near zero and starve the SVM margin. Angle RY matches a classical cosine product (< 5e-15), confirming ZZ plus scaling carried the Kernel.",
                C_TEAL,
            ),
        ],
    )


def slide_6_scaling(c: canvas.Canvas) -> None:
    """Slide 6: Borderless Exp 1 & Exp 2 Figure."""
    draw_chrome(c, 6, "Experiments 1 & 2 · Scaling", "Classical Models Lead Across Qubit Widths and Training Sizes")
    draw_scaled_image(c, FIG_DIR / "report_scaling_and_data.png", PAD_X, 142.0, INNER_W, 314.0)
    draw_bottom_columns(
        c,
        [
            (
                "",
                "Exp 1 · Qubits / Columns (4, 6, 8 on First 5 Splits)",
                "Accuracy stays flat across 4 to 8 features for all models (p = 0.33–0.94, no significant difference found). Glucose, BMI, and age drive the signal while unscaled ZZ variance falls 7.0x at 8q.",
                C_TEAL,
            ),
            (
                "",
                "Exp 2 · Training Size (30 to 200 Patients, 10 Draws)",
                "Evaluated on a shared 154-patient test set: classical models lead at every sample count. Quantum models require no fewer patients, and ZZ VQC hovers near 50% chance at 30–60 patients.",
                C_INDIGO,
            ),
        ],
    )


def slide_7_moons(c: canvas.Canvas) -> None:
    """Slide 7: Borderless Artificial make_moons Control Figure."""
    draw_chrome(c, 7, "Experiment 5 · Artificial Curved Control", "ZZ Quantum Kernel Captures Curves; Both VQCs Trail Linear Baseline")
    draw_scaled_image(c, FIG_DIR / "report_moons_and_exp6.png", PAD_X, 142.0, INNER_W, 314.0)
    draw_bottom_columns(
        c,
        [
            ("Artificial Control", "768-pt make_moons (2 Qubits)", "Evaluated on first 5 splits against a 50% floor to isolate non-linear boundary capacity cleanly.", C_SLATE),
            ("ZZ Kernel = 93.9%", "Beats LogReg +8.2 pts (p = 0.020)", "Wraps smoothly around both crescents; statistically ties RBF SVM (96.1%) and beats Angle Kernel.", C_TEAL),
            ("ZZ VQC = 74.1%", "Trails Linear LogReg (85.7%)", "Even Angle VQC (82.8%) fell below LogReg (p = 0.022), prompting post-hoc Exp 6 diagnostics.", C_CRIMSON),
        ],
    )


def slide_8_wiring_and_depth(c: canvas.Canvas) -> None:
    """Slide 8: Borderless Cropped Layer-2 Wiring Diagrams + Exp 4 & 6 Summary."""
    draw_chrome(c, 8, "Experiments 4 & 6 · VQC Diagnostics", "20 of 48 VQC Dials Were Dead: Fixing Wiring & Depth Did Not Rescue Pima")

    half_w = (INNER_W - 32.0) / 2.0
    rx_start = PAD_X + half_w + 32.0
    vline(c, PAD_X + half_w + 16.0, 162.0, 452.0, col=C_HAIR, lw=0.75)

    panels = [
        (
            PAD_X,
            "Default Layer-2 Wiring: Split Rings (28/48 Live Dials)",
            "Odd ring (1,3,5,7) never touches readout wire 0; 15 dials dead plus 5 Z-blind spins.",
            FIG_DIR / "report_wiring_default.png",
            C_CRIMSON,
        ),
        (
            rx_start,
            "Chain Layer-2 Wiring: Single Ring (38/48 Live Dials)",
            "Rewiring Layer 2 into a (1,1) chain adds +10 live dials without adding parameters.",
            FIG_DIR / "report_wiring_chain.png",
            C_TEAL,
        ),
    ]
    for px, title, sub, fpath, col in panels:
        h_t = draw_para(c, f"<b>{title}</b>", px, 452.0, half_w, size=11.4, leading=14.0, color=col)
        h_s = draw_para(c, sub, px, 452.0 - h_t - 2.0, half_w, font="DocSans-Italic", size=9.2, leading=12.0, color=C_MUTED)
        img_top = 452.0 - h_t - h_s - 8.0
        draw_scaled_image(c, fpath, px, 162.0, half_w, img_top - 162.0)

    draw_para(
        c,
        "Layer 1 chain wiring is identical in both diagrams; readout measures &lt;Z&gt; on qubit 0.",
        PAD_X,
        154.0,
        INNER_W,
        font="DocSans-Italic",
        size=8.8,
        leading=11.0,
        color=C_MUTED,
        align=TA_CENTER,
    )

    draw_bottom_columns(
        c,
        [
            ("60.5%", "Exp 6C: Chain Wiring (Pima)", "38/48 live dials; p = 0.85 vs 61.4% 2L (no sig. diff.).", C_TEAL),
            ("62.0%", "Exp 6D: + Readout Rot (Pima)", "+3 dials on wire 0; p = 0.92 vs 2L (no sig. diff.).", C_BLUE),
            ("54.6 / 60.1%", "Exp 4: 1L / 3L Depth (Pima)", "14 & 51 live dials; neither differs sig. vs 2L.", C_SLATE),
            ("81.3%", "Exp 6A: + Rot (Moons)", "+7.2 pts over 74.1% (borderline p = 0.045, 5 splits).", C_INDIGO),
        ],
    )


def slide_9_conclusions(c: canvas.Canvas) -> None:
    """Slide 9: Editorial Conclusions, Bottom Line & Honest Caveats."""
    draw_chrome(c, 9, "Takeaways & Limitations", "When Are Near-Term Quantum Classifiers Worth It?")

    half_w = (INNER_W - 44.0) / 2.0
    rx = PAD_X + half_w + 44.0
    vline(c, PAD_X + half_w + 22.0, 178.0, 444.0, col=C_HAIR, lw=0.75)

    # Left Column: Where Quantum Worked
    c.setFont("DocSans-Bold", 15.0)
    c.setFillColor(C_TEAL)
    c.drawString(PAD_X, 426.0, "Where Quantum Worked")
    hline(c, PAD_X, PAD_X + 168.0, 418.0, col=C_TEAL, lw=1.4)
    draw_para(
        c,
        "• <b>Matched classical baselines on Pima:</b> Across 25 splits, ZZ Quantum Kernel scored 74.0% against LogReg 74.2% and RBF 75.0% (no significant difference found).<br/><br/>"
        "• <b>Captured curved structure cleanly:</b> On artificial two-moons data, ZZ Kernel reached 93.9%, tying RBF SVM and beating both linear LogReg and unentangled Angle Kernel.<br/><br/>"
        "• <b>Mechanism:</b> Convex SVM optimization leveraged kernel contrast once scaling gamma = 0.5 prevented state collapse.",
        PAD_X,
        404.0,
        half_w,
        size=10.8,
        leading=14.8,
        color=C_TEXT,
    )

    # Right Column: Where Quantum Struggled & Why
    c.setFont("DocSans-Bold", 15.0)
    c.setFillColor(C_CRIMSON)
    c.drawString(rx, 426.0, "Where Quantum Struggled & Why")
    hline(c, rx, rx + 224.0, 418.0, col=C_CRIMSON, lw=1.4)
    draw_para(
        c,
        "• <b>ZZ VQC underfit at high cost:</b> Scored 63.1% on Pima and 74.1% on moons while running ~1,600x slower than classical models.<br/><br/>"
        "• <b>Dead dials were real, not the main blocker:</b> Rewiring (38/48 dials), adding a readout rotation, and sweeping 1 to 3 layers left Pima unchanged.<br/><br/>"
        "• <b>Hypothesis:</b> ZZ encoding scrambles the 8-qubit optimization landscape beyond what shallow Adam training untangles (Angle RX lifted VQC +7.5 pts).",
        rx,
        404.0,
        half_w,
        size=10.8,
        leading=14.8,
        color=C_TEXT,
    )

    # Calm Editorial Callout Strip (NO dark neon bar)
    c.setFillColor(C_TINT)
    c.rect(PAD_X, 92.0, INNER_W, 56.0, stroke=0, fill=1)
    c.setFillColor(C_NAVY)
    c.rect(PAD_X, 92.0, 3.5, 56.0, stroke=0, fill=1)
    draw_para(
        c,
        "<b>Bottom Line:</b> On noisy low-dimensional tabular medical data, classical models remain far faster with no significant accuracy disadvantage.",
        PAD_X + 20.0,
        130.0,
        INNER_W - 36.0,
        size=12.4,
        leading=16.5,
        color=C_NAVY,
    )

    # Quiet Caveats & AI Transparency Strip
    draw_para(
        c,
        "<b>Disclosures:</b> 4 vs 8 VQC grid combos  ·  post-hoc Angle, Exp 4 (unusable 3L wall times), &amp; Exp 6  ·  AI-assisted code, auditing &amp; drafting (all results team-verified)   |   <b>Questions?</b>",
        PAD_X,
        74.0,
        INNER_W,
        size=9.2,
        leading=12.5,
        color=C_MUTED,
        align=TA_CENTER,
    )


def build_slides(out_path: Path = OUT_PDF) -> Path:
    register_fonts()
    c = canvas.Canvas(str(out_path), pagesize=(W, H))
    c.setTitle("Q//Horizon 2026 Presentation - Quantum vs. Classical Classification")
    c.setAuthor("Mohamed Greida, Hamza Mohamed, Khaled Dawoud, Yousef Khater")

    for fn in (
        slide_1_cover,
        slide_2_problem_and_protocol,
        slide_3_models,
        slide_4_main_benchmark,
        slide_5_encoding,
        slide_6_scaling,
        slide_7_moons,
        slide_8_wiring_and_depth,
        slide_9_conclusions,
    ):
        fn(c)
        c.showPage()
    c.save()
    return out_path


if __name__ == "__main__":
    out = build_slides()
    print(f"Exported Slides PDF: {out}")
