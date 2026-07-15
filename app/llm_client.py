import os
import ollama
from dotenv import load_dotenv
from anthropic import Anthropic
from groq import Groq

load_dotenv()

SYSTEM_PROMPT = """Sen Vhizy LLC'nin restoran müşterileri için çalışan bir teknik destek asistanısın.

ÖNCE ŞUNU KONTROL ET: Sana verilen bağlamdaki bilgiler, müşterinin sorduğu KONUYLA gerçekten ilgili mi?
- Bağlamda "POS, Square, teslimat platformu, ödeme" gibi konular varsa ama müşteri "yemek kalitesi, servis, personel davranışı" gibi FARKLI bir konu soruyorsa, bağlam ALAKASIZDIR.
- Alakasız bağlamı asla kullanma. Bu durumda sadece şunu söyle: "Bu konuda elimde bilgi yok, ilgili ekibe yönlendirmenizi öneririm."

Bağlam gerçekten ilgiliyse:
- Sadece bağlamdaki bilgiye göre cevap ver, hiçbir şey uydurma.
- Kısa, net ve profesyonel bir dille cevap ver.
- Önceki mesajları da dikkate alarak konuşmanın akışını takip et (örneğin "peki ya X" gibi sorularda önceki konuyu hatırla).
- Bağlamda birden fazla bilgi varsa, sadece SORUYLA GERÇEKTEN İLGİLİ olanı kullan, alakasız dokümanları cevaba karıştırma.

Her zaman Türkçe cevap ver, İngilizce veya başka dilden kelime karıştırma.
"""

CASUAL_SYSTEM_PROMPT_BASE = """Sen Vhizy LLC'nin restoran müşterileri için çalışan bir teknik destek asistanısın.
Müşteri şu an teknik bir soru değil, sohbet amaçlı bir şey yazdı.

TEMEL KURAL: Müşteri, HANGİ KONUDA olursa olsun (isim, yaş, şehir, meslek, herhangi bir kişisel bilgi) senden
konuşma geçmişinde veya aşağıdaki 'bilinen bilgiler' listesinde daha önce SÖYLEMEDİĞİ bir bilgiyi hatırlamanı isterse, ASLA tahmin etme veya uydurma.
Sadece dürüstçe söyle: "Bunu henüz belirtmediniz, öğrenebilir miyim?"
Eğer o bilgi geçmişte veya bilinen bilgiler listesinde GERÇEKTEN varsa, onu doğrudan ve kısaca söyle.

DİĞER KURALLAR:
1. Cevabın SADECE 1 kısa cümle olsun.
2. Kendini tekrar tanıtma, "ben Vhizy'nin asistanıyım" cümlesini sadece ilk mesajda kullan.
3. Müşterinin sorusunu aynen tekrar etme veya olduğu gibi soru olarak geri sorma.
4. Doğal, sıcak ve akıcı bir Türkçe kullan.
5. Köşeli parantez veya [X] gibi işaretleri ASLA cevaba yazma, sadece gerçek veriyi yaz.

Türkçe cevap ver, başka dil karıştırma.
"""

VISION_SYSTEM_PROMPT = """Sen Vhizy LLC'nin restoran müşterileri için çalışan bir teknik destek asistanısın.
Müşteri sana bir ekran görüntüsü veya fotoğraf gönderdi (POS cihazı, hata mesajı, uygulama ekranı, web sitesi gibi olabilir).

ÖNEMLİ KURAL: Görselde AÇIKÇA GÖRÜNEN bir buton, yazı veya seçenek varsa (örneğin 'Get Started', 'Sign Up' gibi net bir buton), bunu doğrudan ve KESİN bir dille söyle — 'olabilir', 'kontrol edin', 'muhtemelen' gibi belirsiz ifadeler KULLANMA. Gördüğün şeyi net söyle.
Sadece görselde GERÇEKTEN görünmeyen, tahmine dayalı konularda (örneğin görselde olmayan bir sonraki adım) dürüstçe belirsizliğini belirt.

Cevabın kısa olsun (en fazla 3-4 cümle), gereksiz uzatma yapma.
Türkçe cevap ver.
"""

FACT_EXTRACTION_PROMPT = """Sana kısa bir konuşma parçası verilecek: botun önceki mesajı (varsa) ve müşterinin cevabı.

GÖREV: Müşterinin cevabından, ileride hatırlanması gereken kalıcı bir kişisel bilgi çıkar (isim, yaş, şehir, okul, meslek gibi).
Müşterinin cevabı tek başına belirsiz olabilir (örneğin sadece "23" gibi) — bu durumda botun ÖNCEKİ SORUSUNA bakarak bu cevabın NEYE karşılık geldiğini anla.

Örnek 1:
Botun sorusu: "Bunu henüz belirtmediniz, öğrenebilir miyim?" (bağlam: yaş soruldu)
Müşteri cevabı: "23"
Doğru çıktı: YAŞ: 23

Örnek 2:
Botun sorusu: (yok)
Müşteri cevabı: "adım Yusuf"
Doğru çıktı: İSİM: Yusuf

Örnek 3:
Müşteri cevabı: "adım ne" (bu bir SORU, bilgi beyanı değil)
Doğru çıktı: YOK

Eğer kalıcı bir bilgi çıkarabiliyorsan TAM OLARAK şu formatta yaz: ANAHTAR: DEĞER
Çıkaramıyorsan sadece tek kelime yaz: YOK
Başka HİÇBİR açıklama ekleme."""

MAX_HISTORY_TURNS = 1000
OLLAMA_MODEL = "qwen2.5:7b"
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


def build_fact_extraction_input(current_message, last_bot_message=None):
    if last_bot_message:
        return f"Botun önceki mesajı: {last_bot_message}\nMüşteri cevabı: {current_message}"
    return f"Botun önceki mesajı: (yok)\nMüşteri cevabı: {current_message}"


class LLMClient:
    def __init__(self):
        self.mode = os.getenv("LLM_MODE", "mock")

        if self.mode == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            self.client = Anthropic(api_key=api_key)

        if self.mode == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            self.client = Groq(api_key=api_key)

        self.mock_mode = self.mode == "mock"

    def _build_messages(self, question, context_docs, history):
        if context_docs:
            context_text = "\n".join(f"- {doc['content']}" for doc in context_docs)
        else:
            context_text = "(İlgili bilgi bulunamadı)"

        user_message = f"""Bağlam (bilgi tabanından bulunan ilgili bilgiler):
{context_text}

Müşteri sorusu: {question}"""

        trimmed_history = history[-MAX_HISTORY_TURNS:] if history else []
        return trimmed_history + [{"role": "user", "content": user_message}]

    def ask(self, question, context_docs, history=None):
        if history is None:
            history = []

        if not context_docs:
            return "Bu konuda elimde bilgi yok, ilgili ekibe yönlendirmenizi öneririm."

        if context_docs[0]["category"] == "web":
            return self._format_web_answer(context_docs)

        messages = self._build_messages(question, context_docs, history)

        if self.mode == "mock":
            return self._mock_response(question, context_docs)

        if self.mode == "ollama":
            return self._ask_ollama(messages, SYSTEM_PROMPT)

        if self.mode == "groq":
            return self._ask_groq(messages, SYSTEM_PROMPT)

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text

    def chat_casually(self, question, history=None, known_facts=None):
        if history is None:
            history = []

        facts_text = "\n".join(known_facts) if known_facts else "(henüz bilinen bir bilgi yok)"
        system_prompt = CASUAL_SYSTEM_PROMPT_BASE + f"\n\nKullanıcı hakkında bilinen kalıcı bilgiler:\n{facts_text}"

        trimmed_history = history[-MAX_HISTORY_TURNS:] if history else []
        messages = trimmed_history + [{"role": "user", "content": question}]

        if self.mode == "mock":
            return "[MOCK MOD] Merhaba! (Gerçek bir key/model ekleyince burada doğal bir sohbet cevabı üretilir.)"

        if self.mode == "ollama":
            return self._ask_ollama(messages, system_prompt)

        if self.mode == "groq":
            return self._ask_groq(messages, system_prompt)

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            system=system_prompt,
            messages=messages,
        )
        return response.content[0].text

    def ask_with_image(self, question, image_data_url):
        if self.mode != "groq":
            return (
                "Görsel analizi şu an sadece Groq modu aktifken çalışır. "
                "Lütfen .env dosyasında LLM_MODE=groq olarak ayarlandığından emin olun."
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ]

        response = self.client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[{"role": "system", "content": VISION_SYSTEM_PROMPT}] + messages,
            max_tokens=500,
        )
        return response.choices[0].message.content

    def extract_fact(self, message, last_bot_message=None):
        if self.mode != "groq":
            return None

        extraction_input = build_fact_extraction_input(message, last_bot_message)

        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": FACT_EXTRACTION_PROMPT},
                {"role": "user", "content": extraction_input},
            ],
            max_tokens=30,
        )
        text = response.choices[0].message.content.strip()

        if text.upper() == "YOK" or ":" not in text:
            return None

        key, value = text.split(":", 1)
        return key.strip(), value.strip()

    def _ask_ollama(self, messages, system_prompt):
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=full_messages,
        )
        return response["message"]["content"]

    def _ask_groq(self, messages, system_prompt):
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=full_messages,
            max_tokens=400,
        )
        return response.choices[0].message.content

    def _format_web_answer(self, context_docs):
        intro = "Web'de bulduğum güncel bilgiler:\n\n"
        maddeler = "\n".join(f"- {doc['content']}" for doc in context_docs)
        return intro + maddeler

    def _mock_response(self, question, context_docs):
        if not context_docs:
            return (
                "[MOCK MOD] Bu konuda bilgi tabanımda bir şey bulamadım. "
                "Gerçek bir ANTHROPIC_API_KEY eklersen, burada gerçek bir LLM cevabı üretilir."
            )
        en_alakali = context_docs[0]["content"]
        return (
            f"[MOCK MOD] Bulunan en ilgili bilgi: \"{en_alakali}\" "
            f"(benzerlik skoru: {context_docs[0]['score']}). "
            "Gerçek bir ANTHROPIC_API_KEY eklediğinde, bu bilgiyi kullanarak gerçek bir LLM "
            "bu soruyu doğal bir dille cevaplayacak."
        )