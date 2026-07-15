import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

SYSTEM_PROMPT = """Sen Vhizy LLC'nin restoran müşterileri için çalışan bir teknik destek asistanısın.
Kurallar:
- Sadece sana verilen bağlam (context) içindeki bilgiye göre cevap ver.
- Bağlamda olmayan bir şeyi ASLA uydurma. Bilmiyorsan "bu konuda elimde bilgi yok, destek ekibiyle iletişime geçmenizi öneririm" de.
- Kısa, net ve profesyonel bir dille cevap ver.
- Türkçe cevap ver.
"""


class LLMClient:
    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        self.mock_mode = not api_key
        if not self.mock_mode:
            self.client = Anthropic(api_key=api_key)

    def _build_messages(self, question, context_docs):
        if context_docs:
            context_text = "\n".join(f"- {doc['content']}" for doc in context_docs)
        else:
            context_text = "(İlgili bilgi bulunamadı)"

        user_message = f"""Bağlam (bilgi tabanından bulunan ilgili bilgiler):
{context_text}

Müşteri sorusu: {question}"""

        return [{"role": "user", "content": user_message}]

    def ask(self, question, context_docs):
        messages = self._build_messages(question, context_docs)

        if self.mock_mode:
            return self._mock_response(question, context_docs)

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text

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