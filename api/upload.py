import traceback
from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
from utils.chroma_utils import add_documents_to_vectorstore

router = APIRouter()

UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/upload")
def upload_document(file: UploadFile = File(...)):

    if not file.filename.endswith((".pdf", ".txt", ".docx")):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        success = add_documents_to_vectorstore(file_path)
        if not success:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file format. Please use .txt, .pdf, or .docx files."
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error indexing document: {str(e)}")

    return {
        "filename": file.filename,
        "status": "indexed"
    }