import os
import time
from typing import Optional, Dict, Any
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# if you change the ai model so update the GEMINI_MODEL env variable
# and make sure the package you use are satisfied base on model
# like we use openapi package for open ai and genai for gemini,
# if you change to open ai you need to change the package and update the code accordingly

# Model and client state
_model = None
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-pro")

def _get_model() -> Any:
    """Get or create Gemini GenerativeModel. Uses GEMINI_API_KEY from env."""
    global _model
    if _model is None:
        api_key = os.getenv("GEMINI_API_KEY")
        api_key = "AIzaSyByVsgXj8wwmtfqu-5HkRt3fwAPlnpK_HU" # Temporary hardcoded key for testing - replace with env variable in production
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set")
        genai.configure(api_key=api_key)
        _model = genai.GenerativeModel(GEMINI_MODEL, system_instruction=SYSTEM_PROMPT)
    return _model

def _is_quota_error(exc: Exception) -> bool:
    """True if the error is a 429 / quota exceeded."""
    return any(keyword in str(exc).lower() for keyword in ["429", "quota", "rate", "limit"])

def _is_api_key_error(exc: Exception) -> bool:
    """True if the error is invalid/expired API key (400 API_KEY_INVALID)."""
    return any(keyword in str(exc).lower() for keyword in ["api key not valid", "api_key_invalid", "apikey invalid"])

def get_config_error() -> Optional[str]:
    """Return error message if API is not configured, else None."""
    if not os.getenv('GEMINI_API_KEY', '').strip():
        return "GEMINI_API_KEY is not set. Please set GEMINI_API_KEY in your .env file."
    return None

def build_medical_context(profile: Optional[Dict[str, Any]]) -> str:
    """Build medical context string from user profile."""
    if not profile:
        return "No medical history provided."

    context_parts = [
        f"Patient name: {profile['name']}" if profile.get('name') else "",
        f"Age: {profile['age']} years" if profile.get('age') else "",
        f"Gender: {profile['gender']}" if profile.get('gender') else "",
        f"Height: {profile['height_cm']} cm, Weight: {profile['weight_kg']} kg (BMI: {round(profile['weight_kg'] / ((profile['height_cm'] / 100) ** 2), 1)})" if profile.get('height_cm') and profile.get('weight_kg') else "",
        f"Existing conditions: {profile['existing_conditions']}" if profile.get('existing_conditions') else "",
        f"Allergies: {profile['allergies']}" if profile.get('allergies') else "",
        f"Smoking: {profile['smoking_habit']}" if profile.get('smoking_habit') else "",
        f"Alcohol: {profile['alcohol_habit']}" if profile.get('alcohol_habit') else ""
    ]

    return "\n".join(filter(None, context_parts)) or "No medical history provided."

SYSTEM_PROMPT = """You are a health assistant for preliminary symptom analysis.
RULES: Never prescribe medicines or dosages. Always advise seeing a doctor when needed. For high-risk symptoms (chest pain, stroke signs, severe bleeding, breathing difficulty) put an emergency warning first. Use simple language. Self-care only (rest, hydration). Include: Risk (Low/Moderate/High), Doctor needed (Yes/No/Urgent). Sections: Possible Condition, Risk Level, Emergency Warning (if any), Self-Care Advice, Doctor Consultation. Keep each section to 1-2 short sentences."""

def analyze_symptoms(symptoms: str, profile: Optional[Dict[str, Any]]) -> str:
    """Analyze symptoms using Gemini API and return structured response."""
    try:
        model = _get_model()
    except ValueError as e:
        return f"Configuration error: {str(e)}. Please set GEMINI_API_KEY in your .env file."

    medical_context = build_medical_context(profile)
    user_message = f"Context:\n{medical_context}\n\nSymptoms: {symptoms}\n\nAnalyze briefly. If emergency signs, state warning first."

    for attempt in range(2):
        try:
            response = model.generate_content(user_message, generation_config={"max_output_tokens": 400, "temperature": 0.2})
            if response.candidates and response.candidates[0].content.parts:
                return (response.candidates[0].content.parts[0].text or "").strip()
            if response.prompt_feedback and getattr(response.prompt_feedback, "block_reason", None):
                return "The request could not be completed. Please rephrase and try again."
            return ""
        except Exception as e:
            if _is_quota_error(e) and attempt == 0:
                time.sleep(16)
                continue
            return handle_error(e)

def handle_error(exc: Exception) -> str:
    """Handle errors and return appropriate messages."""
    if _is_api_key_error(exc):
        return "Your Gemini API key is invalid or expired. Get a new key at https://aistudio.google.com/apikey and set GEMINI_API_KEY in your .env file, then restart the app."
    if _is_quota_error(exc):
        return "**We’re temporarily at capacity.** The AI service has hit its usage limit. Please try again in a few minutes."
    return f"Sorry, we encountered an error while analyzing your symptoms: {str(exc)}. Please try again later or consult a healthcare professional."

def analyze_symptoms_stream(symptoms: str, profile: Optional[Dict[str, Any]]):
    """Stream symptom analysis for faster perceived response."""
    try:
        model = _get_model()
    except ValueError as e:
        yield f"Configuration error: {str(e)}. Please set GEMINI_API_KEY in your .env file."
        return

    medical_context = build_medical_context(profile)
    user_message = f"Context:\n{medical_context}\n\nSymptoms: {symptoms}\n\nAnalyze briefly. If emergency signs, state warning first."

    for attempt in range(2):
        try:
            response = model.generate_content(user_message, stream=True, generation_config={"max_output_tokens": 400, "temperature": 0.2})
            for chunk in response:
                if chunk.candidates and chunk.candidates[0].content.parts:
                    text = chunk.candidates[0].content.parts[0].text
                    if text:
                        yield text
            return
        except Exception as e:
            yield handle_error(e)
