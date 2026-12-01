"""Render the sample manual (simple markdown: #, ## headings, paragraphs) to a PDF."""
import sys
from fpdf import FPDF

src, dst = sys.argv[1], sys.argv[2]
pdf = FPDF(); pdf.set_auto_page_break(True, 15); pdf.add_page()
for line in open(src, encoding="utf-8").read().splitlines():
    if line.startswith("## "):
        pdf.set_font("Helvetica", "I", 11); pdf.multi_cell(0, 6, line[3:]); pdf.ln(4)
    elif line.startswith("# "):
        pdf.ln(3); pdf.set_font("Helvetica", "B", 13); pdf.multi_cell(0, 7, line[2:]); pdf.ln(1)
    elif line.strip():
        pdf.set_font("Helvetica", "", 10); pdf.multi_cell(0, 5, line); pdf.ln(1)
pdf.output(dst)
print("wrote", dst, pdf.page_no(), "pages")
