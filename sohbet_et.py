from app.rag import KnowledgeBase
from app.llm_client import LLMClient

kb = KnowledgeBase("data/knowledge.json")
llm = LLMClient()

print("Bota soru sormaya başlayabilirsin. Çıkmak için 'q' yaz.\n")

while True:
    soru = input("Sen: ")
    if soru.lower() == "q":
        break

    bulunanlar = kb.search(soru, top_k=3)
    cevap = llm.ask(soru, bulunanlar)

    print(f"\nBot: {cevap}\n")

    if bulunanlar:
        print("--- Kullanılan kaynaklar ---")
        for b in bulunanlar:
            print(f"[{b['score']}] {b['content'][:80]}...")
    else:
        print("--- Hiç ilgili kaynak bulunamadı ---")
    print()