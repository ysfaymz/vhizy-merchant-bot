from app.rag import KnowledgeBase
from app.llm_client import LLMClient
from app.intent import is_technical

kb = KnowledgeBase("data/knowledge.json")
llm = LLMClient()

history = []
last_user_question = None

print("Bota soru sormaya başlayabilirsin. Çıkmak için 'q' yaz.\n")

while True:
    soru = input("Sen: ")
    if soru.lower() == "q":
        break

    if not is_technical(soru):
        cevap = llm.chat_casually(soru, history)
        print(f"\nBot: {cevap}\n")
        history.append({"role": "user", "content": soru})
        history.append({"role": "assistant", "content": cevap})
        continue

    if last_user_question:
        search_query = f"{last_user_question} {soru}"
    else:
        search_query = soru

    bulunanlar = kb.search(search_query, top_k=3)
    cevap = llm.ask(soru, bulunanlar, history)

    print(f"\nBot: {cevap}\n")

    history.append({"role": "user", "content": soru})
    history.append({"role": "assistant", "content": cevap})
    last_user_question = soru

    if bulunanlar:
        print("--- Kullanılan kaynaklar ---")
        for b in bulunanlar:
            print(f"[{b['score']}] {b['content'][:80]}...")
    else:
        print("--- Hiç ilgili kaynak bulunamadı ---")
    print()