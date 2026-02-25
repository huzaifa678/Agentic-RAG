import io
from unittest.mock import patch
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

@patch("api.upload.add_documents_to_vectorstore")  
def test_upload_endpoint(mock_add):
    mock_add.return_value = True

    file_content = b"Hello world"
    files = {"file": ("test.txt", io.BytesIO(file_content), "text/plain")}

    response = client.post("/documents/upload", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "test.txt"
    assert data["status"] == "indexed"

    files_invalid = {"file": ("test.exe", io.BytesIO(file_content), "application/octet-stream")}
    response = client.post("/documents/upload", files=files_invalid)
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]