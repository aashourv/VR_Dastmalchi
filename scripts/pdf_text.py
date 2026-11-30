"""Extract text from a PDF without external binaries (pypdf first, pdfplumber fallback)."""
def pdf_text(path):
    try:
        import pypdf
        return '\n'.join((p.extract_text() or '') for p in pypdf.PdfReader(str(path)).pages)
    except Exception:
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            return '\n'.join((p.extract_text() or '') for p in pdf.pages)
