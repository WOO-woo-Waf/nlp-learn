from pathlib import Path
from io import BytesIO
import textwrap

import fitz
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parent
REPORT_MD = ROOT / "A5_DPO_Report.md"
OUT_PDF = ROOT / "A5_DPO_Report.pdf"
CURVES = [
    ("DPO Training Loss Curve", ROOT / "dpo_loss_curve_instruction_mask1.pdf"),
    ("DPO Reward Margin Curve", ROOT / "dpo_reward_margin_curve_instruction_mask1.pdf"),
]

EVAL_SUMMARY = """AlpacaEval result summary

Model: gpt2-medium355M-dpo-instruction-mask1
Reference outputs: reference_outputs.json
Annotator: qwen_judge

length_controlled_winrate  win_rate  standard_error  n_total  avg_length
77.0688                    74.8270   1.4153          805      123

n_wins / n_wins_base / n_draws / n_total: 602 / 197 / 6 / 805
"""


def add_text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    y = 0.965
    if title:
        ax.text(0.08, y, title, fontsize=16, fontweight="bold", va="top", family="DejaVu Sans")
        y -= 0.045

    for line in lines:
        if not line.strip():
            y -= 0.018
            continue
        if line.startswith("## "):
            y -= 0.01
            ax.text(0.08, y, line[3:], fontsize=12.5, fontweight="bold", va="top", family="DejaVu Sans")
            y -= 0.032
            continue
        if line.startswith("# "):
            continue

        indent = 0.08
        text = line
        if line.startswith("- "):
            text = "\u2022 " + line[2:]
            indent = 0.1
        elif line.startswith("```"):
            continue

        width = 88 if indent == 0.08 else 82
        for wrapped in textwrap.wrap(text, width=width, replace_whitespace=False):
            ax.text(indent, y, wrapped, fontsize=9.5, va="top", family="DejaVu Sans")
            y -= 0.019
            if y < 0.06:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("white")
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis("off")
                y = 0.965

    pdf.savefig(fig)
    plt.close(fig)


def add_pdf_page_as_image(pdf, title, source_pdf):
    doc = fitz.open(source_pdf)
    page = doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    img = plt.imread(BytesIO(pix.tobytes("png")), format="png")

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax_title = fig.add_axes([0.08, 0.92, 0.84, 0.05])
    ax_title.axis("off")
    ax_title.text(0, 0.8, title, fontsize=15, fontweight="bold", va="top", family="DejaVu Sans")

    ax = fig.add_axes([0.08, 0.12, 0.84, 0.76])
    ax.axis("off")
    ax.imshow(img)
    pdf.savefig(fig)
    plt.close(fig)
    doc.close()


def add_eval_summary_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.08, 0.94, "AlpacaEval Win Rate Result", fontsize=15, fontweight="bold", va="top")
    ax.text(
        0.08,
        0.84,
        EVAL_SUMMARY,
        fontsize=10.5,
        family="DejaVu Sans Mono",
        va="top",
        bbox=dict(facecolor="#f4f4f4", edgecolor="#999999", boxstyle="round,pad=0.8"),
    )
    pdf.savefig(fig)
    plt.close(fig)


def main():
    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    with PdfPages(OUT_PDF) as pdf:
        add_text_page(pdf, "Assignment 5: DPO for GPT-2 Human Alignment", lines)
        for title, path in CURVES:
            add_pdf_page_as_image(pdf, title, path)
        add_eval_summary_page(pdf)


if __name__ == "__main__":
    main()
