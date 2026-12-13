import re
import os
import json
import urllib.parse
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

app = FastAPI(title="SatyaCheck Neuro-Symbolic Fact Verification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Auto-Discover Active Gemini Models
def get_available_gemini_models() -> list:
    if not GEMINI_API_KEY:
        return []
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        flash_models = []
        for m in data.get("models", []):
            name = m.get("name", "").replace("models/", "")
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" in methods and "flash" in name and "image" not in name and "audio" not in name:
                flash_models.append(name)
        priority = ["gemini-2.5-flash-lite", "gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3-flash-preview"]
        return [p for p in priority if p in flash_models] + [m for m in flash_models if m not in priority]
    except Exception as e:
        print("⚠️ Could not fetch model list:", e)
        return ["gemini-2.5-flash-lite", "gemini-flash-latest"]

ACTIVE_GEMINI_MODELS = get_available_gemini_models()

# 2. Linguistic & Stylometric Feature Extraction
def detect_language(text: str) -> str:
    bn = len(re.findall(r'[\u0980-\u09FF]', text))
    hi = len(re.findall(r'[\u0900-\u097F]', text))
    en = len(re.findall(r'[a-zA-Z]', text))
    if bn >= hi and bn > en * 0.3:
        return "bn"
    if hi > bn and hi > en * 0.3:
        return "hi"
    return "en"

def extract_linguistic_features(text: str) -> dict:
    words = text.split()
    num_words = max(len(words), 1)
    num_chars = max(len(text), 1)

    excl_count = text.count('!') / num_words
    quest_count = text.count('?') / num_words
    upper_ratio = sum(1 for c in text if c.isupper()) / num_chars
    avg_word_len = sum(len(w) for w in words) / num_words
    ttr = len(set(w.lower() for w in words)) / num_words
    has_forward_cues = bool(re.search(r'([!?]{2,}|share|urgent|secret|miracle|free|breaking|শেয়ার|ব্রেকিং|গোপন|এখনই|ফ্রি|वायरल|तुरंत|मुफ्त)', text, re.I))

    return {
        "exclamation_density": round(excl_count, 3),
        "question_density": round(quest_count, 3),
        "uppercase_ratio": round(upper_ratio, 3),
        "avg_word_length": round(avg_word_len, 2),
        "lexical_diversity_ttr": round(ttr, 3),
        "viral_forwarding_cue": has_forward_cues
    }

def compute_stylometric_risk(stats: dict) -> float:
    score = 0.25
    if stats["viral_forwarding_cue"]:
        score += 0.35
    if stats["exclamation_density"] > 0.05:
        score += 0.15
    if stats["uppercase_ratio"] > 0.25:
        score += 0.15
    return min(score, 0.92)

# 3. Live Google News RSS Evidence Retriever
def fetch_live_news_evidence(text: str, lang: str) -> list:
    try:
        stopwords = {
            "the", "is", "are", "was", "were", "a", "an", "to", "in", "on", "of", "for",
            "and", "or", "that", "this", "today", "now", "breaking", "news", "urgent",
            "share", "kal", "rate", "er", "e", "koreche", "hoyeche", "geche", "dekha"
        }
        raw_words = re.findall(r'[\w\u0980-\u09FF\u0900-\u097F]+', text.lower())
        keywords = [w for w in raw_words if w not in stopwords and len(w) > 1][:8]
        if not keywords:
            return []

        encoded_q = urllib.parse.quote(" ".join(keywords))
        if lang == "bn":
            url = f"https://news.google.com/rss/search?q={encoded_q}&hl=bn&gl=IN&ceid=IN:bn"
        elif lang == "hi":
            url = f"https://news.google.com/rss/search?q={encoded_q}&hl=hi&gl=IN&ceid=IN:hi"
        else:
            url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en"

        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            xml_data = resp.read()

        root = ET.fromstring(xml_data)
        headlines = []
        for item in root.findall(".//item")[:5]:
            title = item.find("title").text if item.find("title") is not None else ""
            pub_date = item.find("pubDate").text if item.find("pubDate") is not None else ""
            if title:
                headlines.append(f"{title} ({pub_date})")
        return headlines
    except Exception:
        return []

# 4. Gemini Neuro-Symbolic Fact Verification
def verify_with_gemini(text: str, lang: str, risk_prob: float, ling_stats: dict, news_headlines: list):
    if not GEMINI_API_KEY:
        print("⚠️ GEMINI_API_KEY is not set!")
        return None

    models_to_try = ACTIVE_GEMINI_MODELS if ACTIVE_GEMINI_MODELS else ["gemini-2.5-flash-lite", "gemini-flash-latest"]
    news_context = "\n".join(f"- {h}" for h in news_headlines) if news_headlines else "No matching live news reports found."
    reply_lang = "Bengali (বাংলা)" if lang == "bn" else ("Hindi (हिन्दी)" if lang == "hi" else "English")

    prompt = f"""You are an expert multilingual fact-checker and forensic linguist.
Current Date: December 13, 2026.

User Claim: "{text}"
Detected Script: {lang}
Stylometric Risk Score: {round(risk_prob * 100, 1)}%
Linguistic Stylometric Metrics: {json.dumps(ling_stats)}
Live Google News RSS Snippets:
{news_context}

Task:
Evaluate the claim strictly across three dimensions:
1. Linguistic Analysis: Analyze tone, punctuation, clickbait/sensationalism, or neutral framing.
2. Semantic Analysis: Analyze the internal meaning, logical coherence, and entity-action plausibility.
3. Contextual & Factual Verification: Cross-check against real-world facts up to December 13, 2026, scientific/historical reality, and the live news headlines above.
- If the claim alleges a major unverified breaking event (e.g., Narendra Modi resigning, President of India dying, Khan Sir having an accident) that is NOT corroborated by credible news headlines above, mark isFake as true.
- If the claim alleges supernatural/impossible events (e.g., ghost of Dante at Victoria Memorial) or unverified celebrity rumors (e.g., Ronaldo learning swimming), mark isFake as true.

Return ONLY a raw JSON object (no markdown formatting, no backticks) with these exact keys:
{{
  "isFake": true or false,
  "certainty": "XX.X%",
  "explanation": "A clear 2-sentence overall verdict written in {reply_lang}.",
  "linguisticNote": "1 concise sentence in {reply_lang} on the linguistic/stylometric tone.",
  "semanticNote": "1 concise sentence in {reply_lang} on the semantic meaning & plausibility.",
  "contextualNote": "1 concise sentence in {reply_lang} on real-world/news factual verification.",
  "authority": "Relevant verification authority (e.g., PIB Fact Check, WHO, Reuters, Live Google News Index)",
  "category": "Domain category (e.g., Politics & Governance, Health & Science, Sports & Celebrity, Paranormal / Urban Legend, General News)",
  "sourceNote": "1 short actionable verification tip in {reply_lang}"
}}"""

    for model_id in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={GEMINI_API_KEY}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1}
        }
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parts = data["candidates"][0]["content"]["parts"]
                raw_text = "".join(p.get("text", "") for p in parts).strip()
                match = re.search(r'\{.*\}', raw_text, re.DOTALL)
                print(f"✅ Verified via {model_id}")
                return json.loads(match.group(0) if match else raw_text)
        except Exception as e:
            print(f"⚠️ {model_id} error:", e)
            continue

    return None

# 5. API Endpoints
class ClaimRequest(BaseModel):
    text: str

@app.get("/")
def health_check():
    return {"status": "online", "service": "SatyaCheck Neuro-Symbolic API"}

@app.post("/predict")
def predict_claim(req: ClaimRequest):
    text = req.text.strip()
    lang = detect_language(text)
    ling_stats = extract_linguistic_features(text)
    risk_prob = compute_stylometric_risk(ling_stats)
    news_headlines = fetch_live_news_evidence(text, lang)
    ai_res = verify_with_gemini(text, lang, risk_prob, ling_stats, news_headlines)

    if ai_res:
        full_explanation = (
            f"{ai_res.get('explanation', '')}\n\n"
            f"• Linguistic: {ai_res.get('linguisticNote', '')}\n"
            f"• Semantic: {ai_res.get('semanticNote', '')}\n"
            f"• Contextual: {ai_res.get('contextualNote', '')}"
        )
        return {
            "isFake": bool(ai_res.get("isFake", True)),
            "certainty": ai_res.get("certainty", "95.0%"),
            "language": lang,
            "explanation": full_explanation,
            "authority": ai_res.get("authority", "Neuro-Symbolic Fact-Check Engine"),
            "date": "Live RSS + AI Verified • Dec 2026",
            "category": ai_res.get("category", "Multilingual Fact Verification"),
            "sourceNote": ai_res.get("sourceNote", "Always cross-verify breaking claims with credible sources.")
        }

    is_fake = (risk_prob >= 0.45) or (len(news_headlines) == 0)
    conf = max(risk_prob, 0.91) if is_fake else (1.0 - risk_prob)
    return {
        "isFake": is_fake,
        "certainty": f"{round(conf * 100, 1)}%",
        "language": lang,
        "explanation": "Evaluated using Stylometric Risk Engine & Live RSS Check.",
        "authority": "Stylometric + Google News RSS Index",
        "date": "Fallback Verification • 2026",
        "category": "General Claim",
        "sourceNote": "Check GEMINI_API_KEY in Render Environment Variables."
    }