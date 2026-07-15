from app.rag import KnowledgeBase
from app.llm_client import LLMClient

kb = KnowledgeBase("data/knowledge.json")
llm = LLMClient()

soru = "POS cihazım donduğunda ne yapmalıyım?"
bulunan_dokumanlar = kb.search(soru)
cevap = llm.ask(soru, bulunan_dokumanlar)

print("Mock mod aktif mi:", llm.mock_mode)
print("Cevap:", cevap)