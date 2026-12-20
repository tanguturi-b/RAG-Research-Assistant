
from fastapi import FastAPI, UploadFile, File
from backend.pdf_reader import extract_text
import shutil

app = FastAPI()

@app.get("/")
def home():
    return {"message": "RAG Research Assistant is running!"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = "uploaded.pdf"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text(file_path)

    return {
        "filename": file.filename,
        "extracted_text": text
    }
