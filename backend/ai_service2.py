import os
import time
from typing import Optional, Dict, Any, Generator
import google.generativeai as genai
from dotenv import load_dotenv

# --------------------------------------------------
# LOAD ENV
# --------------------------------------------------
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY missing in .env")

# Configure once only
genai.configure(api_key=API_KEY)

# Lazy model cache
_model = None


# --------------------------------------------------
# SYSTEM PROMPT
# --------------------------------------------------
SYSTEM_PROMPT = """You are a health assistant for preliminary symptom analysis.
RULES: Never prescribe medicines or dosages. Always advise seeing a doctor when needed.
For high-risk symptoms (chest pain, stroke signs, severe bleeding, breathing difficulty)
put an emergency warning first. Use simple language. Self-care only (rest, hydration).
Include: Risk (Low/Moderate/High), Doctor needed (Yes/No/Urgent).
Sections: Possible Condition, Risk Level, Emergency Warning (if any),
Self-Care Advice, Doctor Consultation. Keep each section to 1-2 short sentences."""


# --------------------------------------------------
# GET MODEL (SAFE SINGLETON)
# --------------------------------------------------
def get_model():
    global _model
    if _model is None:
        _model = genai.GenerativeModel(
            MODEL_NAME,
            system_instruction=SYSTEM_PROMPT
        )
    return _model


# --------------------------------------------------
# ERROR HELPERS
# --------------------------------------------------
def is_quota_error(exc: Exception) -> bool:
    txt = str(exc).lower()
    return "quota" in txt or "rate" in txt or "429" in txt


def is_key_error(exc: Exception) -> bool:
    txt = str(exc).lower()
    return "api key" in txt and "invalid" in txt


# --------------------------------------------------
# MEDICAL CONTEXT BUILDER
# --------------------------------------------------
def build_medical_context(profile: Optional[Dict[str, Any]]) -> str:
    if not profile:
        return "No medical history provided."

    parts = []

    if profile.get("name"):
        parts.append(f"Patient name: {profile['name']}")

    if profile.get("age"):
        parts.append(f"Age: {profile['age']} years")

    if profile.get("gender"):
        parts.append(f"Gender: {profile['gender']}")

    if profile.get("height_cm") and profile.get("weight_kg"):
        bmi = profile["weight_kg"] / ((profile["height_cm"]/100) ** 2)
        parts.append(
            f"Height: {profile['height_cm']} cm, Weight: {profile['weight_kg']} kg (BMI: {round(bmi,1)})"
        )

    if profile.get("existing_conditions"):
        parts.append(f"Existing conditions: {profile['existing_conditions']}")

    if profile.get("allergies"):
        parts.append(f"Allergies: {profile['allergies']}")

    if profile.get("smoking_habit"):
        parts.append(f"Smoking: {profile['smoking_habit']}")

    if profile.get("alcohol_habit"):
        parts.append(f"Alcohol: {profile['alcohol_habit']}")

    return "\n".join(parts) if parts else "No medical history provided."


# --------------------------------------------------
# MAIN ANALYSIS FUNCTION
# --------------------------------------------------
def analyze_symptoms(symptoms: str, profile: Optional[Dict[str, Any]]) -> str:

    model = get_model()

    context = build_medical_context(profile)

    prompt = f"""
Context:
{context}

Symptoms:
{symptoms}

Analyze briefly. If emergency signs, state warning first.
"""

    # Proper exponential retry
    wait = 4
    for _ in range(4):

        try:
            resp = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.2,
                    "max_output_tokens": 400,
                }
            )

            # Modern SDK exposes .text directly
            if hasattr(resp, "text") and resp.text:
                return resp.text.strip()

            return "No response generated."

        except Exception as e:

            if is_key_error(e):
                return "Invalid Gemini API key."

            if is_quota_error(e):
                time.sleep(wait)
                wait *= 2
                continue

            return f"AI error: {str(e)}"

    return "Service temporarily overloaded. Try later."


# --------------------------------------------------
# STREAM VERSION
# --------------------------------------------------
def analyze_symptoms_stream(
        symptoms: str,
        profile: Optional[Dict[str, Any]]
) -> Generator[str, None, None]:

    model = get_model()
    context = build_medical_context(profile)

    prompt = f"""
Context:
{context}

Symptoms:
{symptoms}

Analyze briefly. If emergency signs, state warning first.
"""

    try:
        stream = model.generate_content(
            prompt,
            stream=True,
            generation_config={
                "temperature": 0.2,
                "max_output_tokens": 400
            }
        )

        for chunk in stream:
            if hasattr(chunk, "text") and chunk.text:
                yield chunk.text

    except Exception as e:
        yield f"Streaming error: {str(e)}"
