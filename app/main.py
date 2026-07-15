import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.rag import KnowledgeBase
from app.llm_client import LLMClient
from app.intent import is_technical
from app.memory import load_facts, add_fact

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("vhizy-merchant-bot")

app = FastAPI()

knowledge_base = KnowledgeBase("data/knowledge.json")
llm_client = LLMClient()

EXPECTED_API_KEY = "demo-key-123"

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

sessions = {}


def get_session(session_id):
    if session_id not in sessions:
        sessions[session_id] = {
            "llm_history": [],
            "last_question": None,
            "display": [],
        }
    return sessions[session_id]


class ChatRequest(BaseModel):
    question: str
    session_id: str
    image_base64: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    mock_mode: bool


def verify_api_key(x_api_key):
    if x_api_key != EXPECTED_API_KEY:
        logger.warning("Yetkisiz istek denemesi - geçersiz api key")
        raise HTTPException(status_code=401, detail="Geçersiz API key")


@app.get("/")
def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check():
    return {"status": "ok", "mock_mode": llm_client.mock_mode}


@app.get("/history/{session_id}")
def get_history(session_id: str):
    session = get_session(session_id)
    return {"messages": session["display"]}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, x_api_key: str | None = Header(default=None)):
    verify_api_key(x_api_key)
    session = get_session(request.session_id)

    logger.info(f"[{request.session_id[:8]}] Yeni soru alındı: {request.question[:50]}")

    try:
        if request.image_base64:
            answer = llm_client.ask_with_image(request.question, request.image_base64)
            session["llm_history"].append({"role": "user", "content": f"[Görsel gönderildi] {request.question}"})
            session["llm_history"].append({"role": "assistant", "content": answer})
            session["display"].append({"sender": "user", "text": request.question, "sources": [], "image": request.image_base64})
            session["display"].append({"sender": "bot", "text": answer, "sources": []})
            return ChatResponse(answer=answer, sources=[], mock_mode=llm_client.mock_mode)

        if not is_technical(request.question):
            last_bot_message = None
            if session["llm_history"]:
                last_bot_message = session["llm_history"][-1]["content"]

            fact = llm_client.extract_fact(request.question, last_bot_message)
            if fact:
                key, value = fact
                add_fact(key, value)
                logger.info(f"Kalıcı bilgi kaydedildi: {key} = {value}")

            known_facts = load_facts()
            answer = llm_client.chat_casually(request.question, session["llm_history"], known_facts)
            session["llm_history"].append({"role": "user", "content": request.question})
            session["llm_history"].append({"role": "assistant", "content": answer})
            session["display"].append({"sender": "user", "text": request.question, "sources": []})
            session["display"].append({"sender": "bot", "text": answer, "sources": []})
            return ChatResponse(answer=answer, sources=[], mock_mode=llm_client.mock_mode)

        if session["last_question"]:
            search_query = f"{session['last_question']} {request.question}"
        else:
            search_query = request.question

        relevant_docs = knowledge_base.search(search_query, top_k=3)
        answer = llm_client.ask(request.question, relevant_docs, session["llm_history"])

        session["llm_history"].append({"role": "user", "content": request.question})
        session["llm_history"].append({"role": "assistant", "content": answer})
        session["last_question"] = request.question
        session["display"].append({"sender": "user", "text": request.question, "sources": []})
        session["display"].append({"sender": "bot", "text": answer, "sources": relevant_docs})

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