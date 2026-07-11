from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re

app = Flask(__name__)
CORS(app)

# ---------- LOAD ML MODEL ----------
ml_model   = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ---------- CLEAN TEXT ----------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ---------- STRONG FAKE SIGNALS ----------
# These words almost never appear in real journalism
fake_keywords = [
    "wake up", "share before", "gets deleted", "big pharma",
    "deep state", "anonymous insiders", "mainstream media hiding",
    "they don't want", "you won't believe", "suppressed for decades",
    "cure cancer", "cure diabetes", "miracle cure", "secret cure",
    "doctors hate", "doctors don't want", "banned by government",
    "whistleblower leaks", "cover up", "staged by", "hoax exposed",
    "microchips in vaccine", "5g towers", "illuminati", "new world order",
    "sheeple", "sheep wake up", "before it gets deleted",
]

# ---------- STRONG REAL SIGNALS ----------
# These phrases are characteristic of credible journalism
real_keywords = [
    "according to", "official statement", "press release",
    "confirmed by", "ministry of", "government of",
    "peer reviewed", "published in", "clinical trial",
    "supreme court", "high court", "parliament passed",
    "reserve bank", "election commission", "isro", "nasa",
    "world health organisation", "who confirmed", "united nations",
    "spokesperson said", "data released", "report published",
    "research shows", "study found", "scientists say",
    "university researchers", "journal of", "gazette notification",
    "budget allocation", "official figures", "census data",
    "rbi governor", "chief justice", "prime minister said",
    "cabinet approved", "lok sabha", "rajya sabha",
]

# ---------- ROUTES ----------
@app.route('/')
def home():
    return "🚀 Fake News Detection API running"


@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    cleaned = clean_text(text)

    # ---------- ML MODEL ----------
    vec     = vectorizer.transform([cleaned])
    ml_pred = ml_model.predict(vec)[0]
    ml_prob = ml_model.predict_proba(vec)[0][1]   # probability of REAL

    # ---------- KEYWORD SCORING ----------
    fake_hits = sum(1 for kw in fake_keywords if kw in cleaned)
    real_hits = sum(1 for kw in real_keywords if kw in cleaned)

    # ---------- CAPS & PUNCTUATION CHECK ----------
    caps_ratio = len(re.findall(r'[A-Z]', text)) / max(len(text), 1)
    excl_count = text.count('!')
    question_bait = text.count('?') >= 3

    if caps_ratio > 0.25: fake_hits += 2
    if excl_count >= 2:   fake_hits += 1
    if question_bait:     fake_hits += 1

    # ---------- FINAL DECISION ----------

    # Rule 1: Strong fake keyword override — definitely fake
    if fake_hits >= 2:
        final_label = "FAKE"
        confidence  = min(98, 78 + fake_hits * 4)

    # Rule 2: Strong real keyword override — trust credible language
    elif real_hits >= 2:
        final_label = "REAL"
        # Blend ML probability with keyword confidence
        confidence  = round(min(97, (ml_prob * 0.4 + 0.6) * 100), 2)

    # Rule 3: One real signal + ML says real → REAL
    elif real_hits == 1 and ml_pred == 1:
        final_label = "REAL"
        confidence  = round(ml_prob * 100, 2)

    # Rule 4: One real signal + ML says fake → trust the real signal
    elif real_hits == 1 and ml_pred == 0:
        final_label = "REAL"
        confidence  = 62.0

    # Rule 5: No signals at all — trust ML model
    else:
        if ml_prob >= 0.5:
            final_label = "REAL"
            confidence  = round(ml_prob * 100, 2)
        else:
            final_label = "FAKE"
            confidence  = round((1 - ml_prob) * 100, 2)

    return jsonify({
        "label":           final_label,
        "confidence":      round(confidence, 2),
        "ml_prediction":   "REAL" if ml_pred == 1 else "FAKE",
        "bert_prediction": "N/A",
        "fake_signals":    fake_hits
    })


if __name__ == '__main__':
    app.run(debug=True)