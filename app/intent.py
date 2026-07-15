TECHNICAL_KEYWORDS = [
    "square", "pos", "cihaz", "kart okuyucu", "yazıcı", "kasa", "çekmece",
    "wifi", "internet", "bağlantı", "donuyor", "donduğunda", "çalışmıyor",
    "indirim", "iade", "vergi", "kdv", "fatura", "hediye kart", "sadakat",
    "envanter", "stok", "personel", "şube", "abonelik", "işlem ücreti",
    "komisyon", "teslimat", "delivery", "doordash", "ubereats", "uber eats",
    "grubhub", "sipariş", "kurye", "menü", "menu", "ödeme", "refund",
    "chargeback", "rapor", "dashboard", "entegrasyon", "bahşiş", "split",
    "offline", "güncelleme", "barkod", "kiosk", "online checkout",
]


def is_technical(text):
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in TECHNICAL_KEYWORDS)