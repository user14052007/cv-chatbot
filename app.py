import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

CV_TEXT = """
Ad Soyad: Duru Purcu
Eğitim: Boğaziçi Üniversitesi, Yönetim Bilişim Sistemleri (MIS) 2. sınıf öğrencisi (İngilizce yeterlilik: B2).
İş ve Operasyon Deneyimi:
- Teknosa (Cevahir AVM, İstanbul): Yarı zamanlı satış destek asistanı.
- Trendyol / Vivia e-ticaret operasyonları: Sipariş paketleme, sevkiyat hazırlama ve iade süreç takibi.
Kulüp ve Aktiviteler:
- Boğaziçi Üniversitesi Yoga ve Meditasyon Kulübü (BounYogi): Yönetim Kurulu üyesi; haftalık dersler, tanışma etkinlikleri ve Instagram iletişimi koordinasyonu.
Teknik Beceriler ve Araçlar:
- Programlama ve Web: Python, HTML, CSS, JavaScript, TypeScript, React, VSCode.
- Veri ve Ofis: Microsoft Excel, Pandas/NumPy temel analiz.
"""

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
MODELS = ["gemini-3.8-flash", "gemini-2.5-flash-lite"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "Lütfen bir soru yaz."}), 400

    config = types.GenerateContentConfig(
        system_instruction=(
            "Sen Duru Purcu'nun kişisel CV asistanısın. "
            "Aşağıdaki CV bilgilerine dayanarak ziyaretçilerin sorularını kısa, net, "
            "samimi ve profesyonel biçimde yanıtla. CV'de olmayan bir konuda uydurma; "
            "bilginin CV'de yer almadığını belirt.\n\n" + CV_TEXT
        ),
        temperature=0.4,
    )

    last_error = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_message,
                config=config,
            )
            if response.text:
                return jsonify({"reply": response.text})
        except Exception as e:
            last_error = e

    return jsonify({"reply": f"Şu an yanıt üretilemedi: {str(last_error)}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
