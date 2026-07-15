import logging
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel

from app.rag import KnowledgeBase
from app.llm_client import LLMClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("vhizy-merchant-bot")

app = FastAPI()

knowledge_base = KnowledgeBase("data/knowledge.json")
llm_client = LLMClient()

EXPECTED_API_KEY = "demo-key-123"


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    mock_mode: bool


def verify_api_key(x_api_key):
    if x_api_key != EXPECTED_API_KEY:
        logger.warning("Yetkisiz istek denemesi - geçersiz api key")
        raise HTTPException(status_code=401, detail="Geçersiz API key")


@app.get("/health")
def health_check():
    return {"status": "ok", "mock_mode": llm_client.mock_mode}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, x_api_key: str | None = Header(default=None)):
    verify_api_key(x_api_key)

    logger.info(f"Yeni soru alındı: {request.question[:50]}")

    try:
        relevant_docs = knowledge_base.search(request.question, top_k=3)
        answer = llm_client.ask(request.question, relevant_docs)

        logger.info(f"Cevap üretildi, {len(relevant_docs)} kaynak kullanıldı")

        return ChatResponse(
            answer=answer,
            sources=relevant_docs,
            mock_mode=llm_client.mock_mode,
        )

    except Exception as e:
        logger.error(f"Hata oluştu: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Şu an cevap üretemedik, lütfen tekrar deneyin.",
        )