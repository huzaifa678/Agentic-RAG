from fastapi import FastAPI
from fastapi.concurrency import asynccontextmanager
from api.chat import router as chat_router
from api.upload import router as upload_router
from utils.sqllite_utils import create_chat_history

app = FastAPI(
    title="Agentic RAG API",
    version="1.0.0"
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    create_chat_history()
    yield


app.include_router(chat_router, prefix="/chat", tags=["Chat"])
app.include_router(upload_router, prefix="/documents", tags=["Documents"])

@app.get("/health")
def health():
    return {"status": "ok"}
