import os
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PDF_FOLDER = "pdfs"
DB_PATH = "chroma_db"

def extract_pdf_text(pdf_path):
    """Extracts text from a PDF page by page, falling back to OCR if scanned."""
    documents = []
    print(f"Opening: {os.path.basename(pdf_path)}...")
    doc = fitz.open(pdf_path)

    for page_no in range(len(doc)):
        page = doc[page_no]
        text = page.get_text()

        # Check if page is an image/scanned page
        if not text.strip():
            pix = page.get_pixmap()
            img_path = f"temp_ocr_page.png"
            pix.save(img_path)

            try:
                text = pytesseract.image_to_string(Image.open(img_path))
            except Exception as e:
                text = f"[OCR Extraction Failed on Page {page_no + 1}]"
            finally:
                if os.path.exists(img_path):
                    os.remove(img_path)

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": os.path.basename(pdf_path),
                    "page": page_no + 1
                }
            )
        )
    return documents

def main():
    if not os.path.exists(PDF_FOLDER):
        os.makedirs(PDF_FOLDER)
        print(f"Created '{PDF_FOLDER}' folder. Please place your 10+ massive PDFs inside it and rerun.")
        return

    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    if len(pdf_files) < 10:
        print(f"Warning: Found only {len(pdf_files)} PDFs. The challenge specifies a minimum of 10 large PDFs.")

    all_docs = []
    for file in pdf_files:
        path = os.path.join(PDF_FOLDER, file)
        all_docs.extend(extract_pdf_text(path))

    print(f"\nTotal pages extracted: {len(all_docs)}")
    print("Splitting text into structural chunks...")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)
    print(f"Created {len(chunks)} text chunks.")

    print("Generating embeddings and building HNSW Index via Chroma...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH,
        collection_metadata={"hnsw:space": "cosine"} 
    )
    
    print("\n🎉 Success! Precomputed HNSW Vector Database is saved and ready.")

if __name__ == "__main__":
    main()