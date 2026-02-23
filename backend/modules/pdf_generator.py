from fpdf import FPDF

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Audio Summary Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf(transcript, summary, output_path):
    """
    Generates a PDF report with the transcript and summary.
    Handles potential Unicode encoding issues.
    """
    pdf = PDFReport()
    pdf.add_page()
    
    # Simple cleanup of text to avoid FPDF 1.7.2 encoding errors
    # FPDF only supports Latin-1 by default. We replace non-Latin characters.
    def clean_text(t):
        if not t: return ""
        return t.encode('latin-1', 'replace').decode('latin-1')

    # Summary Section
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Executive Summary', 0, 1, 'L')
    pdf.set_font('Arial', '', 11)
    pdf.multi_cell(0, 10, clean_text(summary))
    pdf.ln(10)
    
    # Transcript Section
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Full Transcript', 0, 1, 'L')
    pdf.set_font('Arial', '', 10)
    pdf.multi_cell(0, 10, clean_text(transcript))
    
    pdf.output(output_path)
