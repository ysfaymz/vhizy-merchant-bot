from app.rag import KnowledgeBase

kb = KnowledgeBase("data/knowledge.json")

test_sorulari = [
    "yazici calismiyor",
    "kdv oranini nasil degistiririm",
    "kurye siparisi bulamiyor",
    "square abonelik ucreti nedir",
    "musteri parasini geri istiyor",
]

for soru in test_sorulari:
    sonuclar = kb.search(soru, top_k=1)
    print(f"\nSORU: {soru}")
    if sonuclar:
        print(f"  [{sonuclar[0]['score']}] {sonuclar[0]['content'][:100]}")
    else:
        print("  BOŞ SONUÇ")