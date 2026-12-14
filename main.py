# ===================================================================
# Oral Cancer Screening — FastAPI Backend
# Run locally with: uvicorn main:app --reload --port 8000
# Then open http://127.0.0.1:8000/docs to test it in the browser
# ===================================================================
import io
import json
import base64
import os
import math
import asyncio
import sqlite3
import hashlib
import secrets
import httpx
import numpy as np
import tensorflow as tf
from groq import Groq
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# ---------------------------------------------------------------
# 1. App setup
# ---------------------------------------------------------------
app = FastAPI(title="Oral Cancer Screening API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ---------------------------------------------------------------
# 2. Load model + class mapping once at startup (not per-request)
# ---------------------------------------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "oral_cancer_model.keras")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "class_indices.json")
INDEX_PATH = os.path.join(BASE_DIR, "index.html")
IMG_SIZE = (224, 224)

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_MAP_PATH) as f:
    class_indices = json.load(f)            # e.g. {"cancer": 0, "non cancer": 1}

# Flip it so we can go from predicted index -> label
idx_to_class = {v: k for k, v in class_indices.items()}
print("Loaded class mapping:", idx_to_class)

# Decide which index corresponds to "cancer" — used below for clearer output
CANCER_LABEL = "cancer"

def interpret_prediction(img_array: np.ndarray):
    """Turn the model's raw output into (predicted_class, confidence, cancer_probability).
    Handles both a 2-node softmax head and a 1-node sigmoid head."""
    pred = model.predict(img_array, verbose=0)[0]
    
    if pred.size >= 2:
        # Softmax head: outputs follow class_indices order -> index 0 = "cancer"
        cancer_prob = float(pred[0])
        predicted_idx = int(np.argmax(pred))
        confidence = float(pred[predicted_idx])
    else:
        # Sigmoid head: output ≈ P(class 1) = P("non cancer")
        p = float(pred[0])
        cancer_prob = 1.0 - p
        predicted_idx = 1 if p > 0.5 else 0
        confidence = p if p > 0.5 else 1.0 - p
        
    return idx_to_class[predicted_idx], confidence, cancer_prob

# ---------------------------------------------------------------
# 2b. Grad-CAM setup
# ---------------------------------------------------------------
LAST_CONV_LAYER = "out_relu"  # MobileNetV2's final conv activation layer
base_model_ref = model.layers[0]  # the MobileNetV2 functional sub-model
last_conv_layer_model = tf.keras.Model(
    base_model_ref.input, base_model_ref.get_layer(LAST_CONV_LAYER).output
)

_classifier_input = tf.keras.Input(shape=last_conv_layer_model.output.shape[1:])
_x = _classifier_input
for _layer in model.layers[1:]:
    _x = _layer(_x)
classifier_model = tf.keras.Model(_classifier_input, _x)

def make_gradcam_heatmap(img_array: np.ndarray) -> np.ndarray:
    """Returns a 0-1 normalized heatmap array showing which regions of the
    image most influenced the model's prediction."""
    with tf.GradientTape() as tape:
        conv_output = last_conv_layer_model(img_array)
        tape.watch(conv_output)
        preds = classifier_model(conv_output)

        # Target the predicted class (the one with the highest probability)
        if preds.shape[-1] >= 2:
            pred_idx = tf.argmax(preds[0])
            class_channel = preds[:, pred_idx]
        else:
            # Sigmoid output represents P(class 1 = "non cancer").
            # When cancer is predicted (p <= 0.5), differentiate 1 - p = P("cancer")
            # so Grad-CAM highlights features driving the cancer prediction.
            p_non_cancer = preds[:, 0]
            class_channel = tf.where(
                p_non_cancer[0] <= 0.5, 1.0 - p_non_cancer, p_non_cancer
            )

        grads = tape.gradient(class_channel, conv_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_output = conv_output[0]
        heatmap = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(original_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> str:
    """Resizes the heatmap to match the original image, colors it, blends it 
    over the original photo, and returns a base64 PNG data URL."""
    orig = ImageOps.exif_transpose(original_img).convert("RGB").resize(
        IMG_SIZE, Image.Resampling.BILINEAR
    )
    orig_arr = np.array(orig).astype(np.float32)
    heatmap_img = Image.fromarray(np.uint8(heatmap * 255)).resize(
        IMG_SIZE, Image.Resampling.BILINEAR
    )
    heatmap_arr = np.array(heatmap_img).astype(np.float32) / 255.0  # 0-1

    # Simple red-hot colormap
    red = heatmap_arr * 255
    green = np.clip((heatmap_arr - 0.5) * 2, 0, 1) * 180
    blue = np.zeros_like(heatmap_arr)
    color_heatmap = np.stack([red, green, blue], axis=-1)
    
    blended = orig_arr * (1 - alpha * heatmap_arr[..., None]) + color_heatmap * (alpha * heatmap_arr[..., None])
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

# ---------------------------------------------------------------
# 2c. Groq client for the in-app assistant (free tier, no card required).
# Get a key at console.groq.com, then set it as an environment
# variable, or in .env, since load_dotenv() is already active:
#   GROQ_API_KEY=gsk_...
# ---------------------------------------------------------------
CHAT_SYSTEM_PROMPT = (
    "You are Ask Sentry, the patient-friendly clinical assistant for the Sentry oral health screening app. "
    "Respond in a calm, professional, reassuring, and simple tone that any patient can easily understand. "
    "Guidelines: "
    "(1) Answer the user's question directly in 2 to 4 clear, complete sentences (or up to 3 short bullet points when listing steps). "
    "(2) If screening context is provided, reference their actual risk level, combined score, and reported risk factors clearly without technical jargon. "
    "(3) Never diagnose cancer or rule it out; never override the app's risk level. "
    "(4) For medium or high risk results, or any oral lesion lasting 3+ weeks, clearly advise consulting a dentist, ENT specialist, or oral surgeon (and mention they can use the Hospitals page). "
    "(5) Never end mid-sentence. If asked about unrelated topics, politely guide the conversation back to oral health and Sentry screening."
)

GROQ_MODEL = "openai/gpt-oss-20b"  # fast, current, free-tier friendly
GEMINI_MODELS = [
    "gemini-3.1-flash-lite-preview",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3-flash-preview",
]

groq_api_key = os.environ.get("GROQ_API_KEY")
gemini_api_key = os.environ.get("GEMINI_API_KEY")

if groq_api_key:
    groq_client = Groq(api_key=groq_api_key)
    print("Groq AI Assistant configured successfully.")
else:
    groq_client = None

if gemini_api_key:
    print("Gemini AI Assistant configured successfully.")

if not groq_client and not gemini_api_key:
    print("WARNING: Neither GROQ_API_KEY nor GEMINI_API_KEY found. Chat will use built-in guidance fallback.")

# ---------------------------------------------------------------
# 3. Response schema (what /predict returns)
# ---------------------------------------------------------------
class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    cancer_probability: float
    risk_level: str
    disclaimer: str
    heatmap_image: str | None = None  # base64 PNG data URL showing model focus areas

# ---------------------------------------------------------------
# 4. Helper: preprocess uploaded image to match training pipeline
# ---------------------------------------------------------------
def preprocess_image(file_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file. Please upload a valid JPG or PNG image.")

    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0  # same rescale=1./255 as training
    arr = np.expand_dims(arr, axis=0)              # add batch dimension
    return arr

# ---------------------------------------------------------------
# 5. Helper: turn raw sigmoid output into a risk level
#    Thresholds are intentionally cautious: for a screening tool,
#    a missed cancer case (false negative) is far costlier than an
#    unnecessary "please see a doctor" nudge (false positive). So
#    we flag medium/high risk earlier than a bare 50/50 cutoff would.
# ---------------------------------------------------------------
def get_risk_level(cancer_probability: float) -> str:
    if cancer_probability >= 0.5:
        return "high"
    elif cancer_probability >= 0.25:
        return "medium"
    else:
        return "low"

# ---------------------------------------------------------------
# 6. Health check & Frontend serving
# ---------------------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Oral cancer screening API is running"}

@app.get("/")
def root(request: Request):
    accept = request.headers.get("accept", "")
    if "text/html" in accept and os.path.exists(INDEX_PATH):
        return FileResponse(INDEX_PATH)
    return {"status": "ok", "message": "Oral cancer screening API is running"}

@app.get("/app")
def serve_app():
    if not os.path.exists(INDEX_PATH):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(INDEX_PATH)

def _validate_image_upload(file: UploadFile):
    ctype = (file.content_type or "").lower()
    if ctype and not ctype.startswith("image/") and ctype != "application/octet-stream":
        raise HTTPException(status_code=400, detail="File must be an image (JPG, PNG, or WebP)")

# ---------------------------------------------------------------
# 7. Main prediction endpoint
# ---------------------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    _validate_image_upload(file)

    file_bytes = await file.read()
    img_array = preprocess_image(file_bytes)

    # Use the smart interpreter instead of assuming sigmoid output
    predicted_class, confidence, cancer_prob = interpret_prediction(img_array)
    risk_level = get_risk_level(cancer_prob)

    try:
        heatmap = make_gradcam_heatmap(img_array)
        original_img = Image.open(io.BytesIO(file_bytes))
        heatmap_data_url = overlay_heatmap(original_img, heatmap)
    except Exception:
        heatmap_data_url = None

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=round(float(confidence), 4),
        cancer_probability=round(cancer_prob, 4),
        risk_level=risk_level,
        disclaimer=(
            "This is an AI-assisted screening result, not a medical diagnosis. "
            "Please consult a qualified doctor or dentist for an accurate evaluation."
        ),
        heatmap_image=heatmap_data_url,
    )

# ---------------------------------------------------------------
# 8. Risk questionnaire
# ---------------------------------------------------------------
class QuestionnaireInput(BaseModel):
    tobacco_use: bool = False
    alcohol_use: bool = False
    gutka_paan_use: bool = False
    lesion_duration_weeks: int = 0
    pain_or_bleeding: bool = False
    difficulty_swallowing: bool = False
    family_history: bool = False
    age: int = 30

class QuestionnaireResponse(BaseModel):
    risk_score: float
    risk_level: str
    contributing_factors: list[str]

def calculate_questionnaire_risk(data: QuestionnaireInput) -> QuestionnaireResponse:
    score = 0.0
    factors = []

    if data.tobacco_use:
        score += 0.25
        factors.append("Tobacco use")
    if data.gutka_paan_use:
        score += 0.25
        factors.append("Gutka/paan/areca nut use")
    if data.alcohol_use:
        score += 0.10
        factors.append("Regular alcohol use")
    if data.pain_or_bleeding:
        score += 0.15
        factors.append("Lesion pain or bleeding")
    if data.difficulty_swallowing:
        score += 0.10
        factors.append("Difficulty swallowing")
    if data.family_history:
        score += 0.10
        factors.append("Family history")
    if data.lesion_duration_weeks >= 3:
        score += 0.15
        factors.append("Lesion persisting 3+ weeks")
    if data.age >= 40:
        score += 0.10
        factors.append("Age 40+")

    score = min(score, 1.0)
    risk_level = get_risk_level(score)

    return QuestionnaireResponse(
        risk_score=round(score, 4),
        risk_level=risk_level,
        contributing_factors=factors,
    )

@app.post("/risk-score", response_model=QuestionnaireResponse)
async def risk_score(data: QuestionnaireInput):
    return calculate_questionnaire_risk(data)

# ---------------------------------------------------------------
# 9. Combined screening endpoint
# ---------------------------------------------------------------
class CombinedResponse(BaseModel):
    image_prediction: PredictionResponse
    questionnaire_result: QuestionnaireResponse
    overall_risk_score: float
    overall_risk_level: str
    disclaimer: str

# Note: Form(...) is used so FastAPI correctly parses multipart/form-data 
# from your frontend alongside the image file upload.
@app.post("/screen", response_model=CombinedResponse)
async def screen(
    request: Request,
    tobacco_use: bool | None = Form(None),
    alcohol_use: bool | None = Form(None),
    gutka_paan_use: bool | None = Form(None),
    lesion_duration_weeks: int | None = Form(None),
    pain_or_bleeding: bool | None = Form(None),
    difficulty_swallowing: bool | None = Form(None),
    family_history: bool | None = Form(None),
    age: int | None = Form(None),
    file: UploadFile = File(...),
):
    _validate_image_upload(file)

    qp = request.query_params
    def _q_bool(val: bool | None, key: str) -> bool:
        if val is not None:
            return val
        raw = qp.get(key)
        return str(raw).lower() in ("true", "1", "yes", "on") if raw is not None else False

    def _q_int(val: int | None, key: str, default: int) -> int:
        if val is not None:
            return val
        raw = qp.get(key)
        try:
            return int(raw) if raw is not None else default
        except ValueError:
            return default

    tobacco_use = _q_bool(tobacco_use, "tobacco_use")
    alcohol_use = _q_bool(alcohol_use, "alcohol_use")
    gutka_paan_use = _q_bool(gutka_paan_use, "gutka_paan_use")
    lesion_duration_weeks = _q_int(lesion_duration_weeks, "lesion_duration_weeks", 0)
    pain_or_bleeding = _q_bool(pain_or_bleeding, "pain_or_bleeding")
    difficulty_swallowing = _q_bool(difficulty_swallowing, "difficulty_swallowing")
    family_history = _q_bool(family_history, "family_history")
    age = _q_int(age, "age", 30)

    file_bytes = await file.read()
    img_array = preprocess_image(file_bytes)
    
    # Use the smart interpreter instead of assuming sigmoid output
    predicted_class, confidence, cancer_prob = interpret_prediction(img_array)
    image_risk_level = get_risk_level(cancer_prob)

    # Grad-CAM
    try:
        heatmap = make_gradcam_heatmap(img_array)
        original_img = Image.open(io.BytesIO(file_bytes))
        heatmap_data_url = overlay_heatmap(original_img, heatmap)
    except Exception:
        heatmap_data_url = None

    image_result = PredictionResponse(
        predicted_class=predicted_class,
        confidence=round(float(confidence), 4),
        cancer_probability=round(cancer_prob, 4),
        risk_level=image_risk_level,
        disclaimer="This is an AI-assisted screening result, not a medical diagnosis.",
        heatmap_image=heatmap_data_url,
    )

    # Questionnaire
    q_input = QuestionnaireInput(
        tobacco_use=tobacco_use,
        alcohol_use=alcohol_use,
        gutka_paan_use=gutka_paan_use,
        lesion_duration_weeks=lesion_duration_weeks,
        pain_or_bleeding=pain_or_bleeding,
        difficulty_swallowing=difficulty_swallowing,
        family_history=family_history,
        age=age,
    )
    q_result = calculate_questionnaire_risk(q_input)

    overall_score = round((cancer_prob * 0.7) + (q_result.risk_score * 0.3), 4)
    overall_level = get_risk_level(overall_score)

    return CombinedResponse(
        image_prediction=image_result,
        questionnaire_result=q_result,
        overall_risk_score=overall_score,
        overall_risk_level=overall_level,
        disclaimer=(
            "This screening combines an AI image analysis with a symptom questionnaire. "
            "It is NOT a medical diagnosis. Please consult a qualified doctor or dentist, "
            "especially if your risk level is medium or high."
        ),
    )

# ---------------------------------------------------------------
# 10. AI chat assistant (Groq, Gemini, + built-in fallback)
# ---------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str   # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    screening_context: dict | None = None
    history: list[ChatMessage] = []

class ChatResponse(BaseModel):
    reply: str

def _local_chat_fallback(user_msg: str, ctx: dict | None) -> str:
    """Provides safe, context-aware oral screening guidance when external LLM APIs are unreachable."""
    msg = (user_msg or "").lower()
    if ctx:
        level = str(ctx.get("overall_risk_level") or "unknown").lower()
        score = ctx.get("overall_risk_score")
        img = ctx.get("image_prediction") or {}
        q = ctx.get("questionnaire_result") or {}
        factors = q.get("contributing_factors") or []
        score_txt = f" (combined score {float(score):.2f})" if score is not None else ""
        if level == "high":
            base = (
                f"Your screening shows a HIGH risk signal{score_txt}. This is not a diagnosis, "
                "but you should book an in-person exam with a dentist, ENT specialist, or oral/maxillofacial "
                "surgeon promptly—ideally this week."
            )
        elif level == "medium":
            base = (
                f"Your screening shows a MEDIUM risk signal{score_txt}. While many oral spots turn out to be "
                "harmless, please schedule a dental or ENT check-up within 1–2 weeks to be sure."
            )
        else:
            base = (
                f"Your screening shows a LOW risk signal{score_txt}. Most minor spots heal within 2–3 weeks, "
                "but if any sore persists beyond 3 weeks, bleeds, or grows, have a dentist or doctor examine it."
            )
        if "heatmap" in msg or "grad-cam" in msg or "look" in msg:
            return (
                "The Grad-CAM heatmap highlights the areas of your photo that most influenced the image model's "
                f"reading ({img.get('predicted_class', 'N/A')}). Warmer red/orange regions carried more weight, "
                "though it is only an AI transparency tool—not a medical map of disease."
            )
        if factors and ("factor" in msg or "symptom" in msg or "why" in msg or "score" in msg):
            return base + " Reported factors contributing to your score: " + ", ".join(factors) + "."
        return base + " You can also use the Nearby Hospitals tool below to find an oral specialist or hospital near you."

    if "hospital" in msg or "doctor" in msg or "clinic" in msg or "where" in msg:
        return (
            "You can use the Nearby Hospitals finder on this page—either share your GPS location or enter your city "
            "or area—to see top-rated hospitals, cancer centers, ENT specialists, and dental clinics near you."
        )
    return (
        "Sentry combines an oral photo classifier with a short symptom check to flag lesions that may need a doctor's "
        "or dentist's attention. It is a screening aid, not a diagnosis—always consult a qualified healthcare "
        "professional for any persistent sore, lump, bleeding, or patch lasting more than 3 weeks."
    )

async def _call_gemini_chat(summary_str: str, req: ChatRequest) -> str | None:
    if not gemini_api_key:
        return None
    contents = []
    for m in req.history[-10:]:
        role = "model" if m.role == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m.content}]})
    contents.append({
        "role": "user",
        "parts": [{"text": f"[Screening context: {summary_str}]\n\n{req.message}"}],
    })
    async with httpx.AsyncClient(timeout=12.0) as client:
        for model_name in GEMINI_MODELS:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            max_tok = 1200 if "3-flash" in model_name else 550
            req_payload = {
                "systemInstruction": {"parts": [{"text": CHAT_SYSTEM_PROMPT}]},
                "contents": contents,
                "generationConfig": {"maxOutputTokens": max_tok, "temperature": 0.45},
            }
            try:
                resp = await client.post(url, params={"key": gemini_api_key}, json=req_payload)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    continue
                cand = candidates[0]
                if cand.get("finishReason") == "MAX_TOKENS":
                    continue
                parts = (cand.get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                if text:
                    return text
            except Exception:
                continue
    return None

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # Build a lightweight summary of the screening result instead of
    # forwarding the whole object — it may contain a large base64 image
    # (the Grad-CAM heatmap), which blows past token limits for no benefit
    # to the chatbot's answer quality.
    if req.screening_context:
        ctx = req.screening_context
        img = ctx.get("image_prediction", {}) or {}
        q = ctx.get("questionnaire_result", {}) or {}
        summary = {
            "overall_risk_level": ctx.get("overall_risk_level"),
            "overall_risk_score": ctx.get("overall_risk_score"),
            "image_prediction": {
                "predicted_class": img.get("predicted_class"),
                "confidence": img.get("confidence"),
                "cancer_probability": img.get("cancer_probability"),
                "risk_level": img.get("risk_level"),
            },
            "questionnaire_result": {
                "risk_score": q.get("risk_score"),
                "risk_level": q.get("risk_level"),
                "contributing_factors": q.get("contributing_factors"),
            },
        }
        context_str = json.dumps(summary)
    else:
        context_str = "No screening has been completed yet."

    if groq_client is not None:
        messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
        messages += [{"role": m.role, "content": m.content} for m in req.history[-10:]]
        messages.append({
            "role": "user",
            "content": f"[Screening context: {context_str}]\n\n{req.message}",
        })
        try:
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                max_tokens=400,
                temperature=0.7,
            )
            reply_text = (response.choices[0].message.content or "").strip()
            if reply_text:
                return ChatResponse(reply=reply_text)
        except Exception as e:
            print("Groq chat fallback triggered:", e)

    if gemini_api_key:
        try:
            reply_text = await _call_gemini_chat(context_str, req)
            if reply_text:
                return ChatResponse(reply=reply_text)
        except Exception as e:
            print("Gemini chat fallback triggered:", e)

    return ChatResponse(reply=_local_chat_fallback(req.message, req.screening_context))

# ---------------------------------------------------------------
# 10a. Nearby Hospitals & Specialists Finder (OpenStreetMap)
# ---------------------------------------------------------------
OSM_HEADERS = {"User-Agent": "SentryOralScreening/1.0 (oral-health-screening-app)"}
OVERPASS_ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]

MAJOR_HOSPITAL_KEYWORDS = (
    "cancer", "oncology", "tumor", "tumour", "apollo", "yashoda", "kims",
    "aiims", "tata", "fortis", "max ", "manipal", "narayana", "medanta",
    "care ", "aster", "continental", "aig", "rainbow", "nims", "medical college",
    "super speciality", "super specialty", "multispeciality", "multispecialty",
    "multi-speciality", "institute", "general hospital", "government hospital",
    "teaching hospital", "civil hospital", "district hospital", "maxillofacial",
    "oral", "ent ", "ear nose", "head and neck", "head & neck",
)

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def _classify_facility(name: str, tags: dict, raw_type: str = "") -> tuple[str, str]:
    text = " ".join([
        name,
        raw_type or "",
        str(tags.get("healthcare", "")),
        str(tags.get("healthcare:speciality", "")),
        str(tags.get("amenity", "")),
    ]).lower()
    if any(k in text for k in ("cancer", "oncology", "tumor", "tumour")):
        return "cancer", "Cancer & Oncology Hospital"
    if any(k in text for k in ("ent", "ear, nose", "ear nose", "otolaryngology", "head and neck", "head & neck")):
        return "ent", "ENT & Head-Neck Care"
    if any(k in text for k in ("dental", "dentist", "maxillofacial", "oral")):
        return "dental", "Dental & Oral Care"
    if tags.get("amenity") == "hospital" or tags.get("healthcare") == "hospital" or raw_type == "hospital":
        return "hospital", "Multi-Specialty / General Hospital"
    return "clinic", "Medical Clinic"

def _score_hospital(item: dict) -> float:
    name_l = item["name"].lower()
    cat = item["category"]
    dist = item["distance_km"]
    score = 0.0

    # Facility tier: prioritize full hospitals & cancer centers first
    if cat == "cancer":
        score += 120.0
    elif cat == "hospital":
        score += 90.0
    elif cat == "ent":
        score += 75.0
    elif cat == "dental":
        score += 65.0
    else:
        score += 35.0

    # Well-known / specialized / major hospital signals
    for kw in MAJOR_HOSPITAL_KEYWORDS:
        if kw in name_l:
            score += 25.0
            break
    if any(k in name_l for k in ("cancer", "oncology", "medical college", "institute", "super special")):
        score += 25.0

    # Metadata completeness (well-established facilities have phone, website, address, emergency)
    if item.get("emergency"):
        score += 15.0
    if item.get("phone"):
        score += 10.0
    if item.get("website"):
        score += 12.0
    if item.get("address"):
        score += 8.0

    # Distance penalty so closer well-rated hospitals lead
    score -= dist * 3.5
    return score

def _format_osm_address(tags: dict, display_name: str = "") -> str:
    parts = [
        tags.get("addr:housenumber"),
        tags.get("addr:street") or tags.get("addr:road"),
        tags.get("addr:suburb") or tags.get("addr:neighbourhood") or tags.get("addr:locality"),
        tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:district"),
        tags.get("addr:postcode"),
    ]
    cleaned = [str(p).strip() for p in parts if p]
    if cleaned:
        return ", ".join(dict.fromkeys(cleaned))
    if display_name:
        seg = [s.strip() for s in display_name.split(",")[1:4] if s.strip()]
        return ", ".join(seg)
    return ""

async def _nominatim_geocode(client: httpx.AsyncClient, query: str) -> tuple[float, float, str] | None:
    r = await client.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": query, "format": "jsonv2", "limit": 1, "addressdetails": 1},
        headers=OSM_HEADERS,
    )
    if r.status_code != 200:
        return None
    rows = r.json()
    if not rows:
        return None
    top = rows[0]
    return float(top["lat"]), float(top["lon"]), top.get("display_name", query)

async def _nominatim_reverse(client: httpx.AsyncClient, lat: float, lon: float) -> str:
    try:
        r = await client.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "jsonv2"},
            headers=OSM_HEADERS,
        )
        if r.status_code == 200:
            data = r.json()
            addr = data.get("address") or {}
            parts = [
                addr.get("suburb") or addr.get("neighbourhood") or addr.get("town") or addr.get("village"),
                addr.get("city") or addr.get("state_district") or addr.get("county"),
                addr.get("state"),
            ]
            label = ", ".join(p for p in parts if p)
            if label:
                return label
    except Exception:
        pass
    return f"{lat:.4f}, {lon:.4f}"

async def _query_overpass(client: httpx.AsyncClient, lat: float, lon: float, radius_m: int = 10000) -> list[dict]:
    q = (
        f"[out:json][timeout:10];("
        f'node["amenity"="hospital"](around:{radius_m},{lat},{lon});'
        f'way["amenity"="hospital"](around:{radius_m},{lat},{lon});'
        f'node["healthcare"="hospital"](around:{radius_m},{lat},{lon});'
        f'way["healthcare"="hospital"](around:{radius_m},{lat},{lon});'
        f'node["amenity"="dentist"](around:{min(radius_m, 6000)},{lat},{lon});'
        f");out center 40;"
    )
    for url in OVERPASS_ENDPOINTS:
        try:
            r = await client.post(url, data={"data": q}, headers=OSM_HEADERS, timeout=10.0)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                return r.json().get("elements", [])
        except Exception:
            continue
    return []

async def _query_nominatim_places(client: httpx.AsyncClient, lat: float, lon: float, term: str) -> list[dict]:
    delta = 0.14  # ~15km box
    viewbox = f"{lon - delta},{lat + delta},{lon + delta},{lat - delta}"
    try:
        r = await client.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": term,
                "format": "jsonv2",
                "addressdetails": 1,
                "extratags": 1,
                "viewbox": viewbox,
                "bounded": 1,
                "limit": 12,
            },
            headers=OSM_HEADERS,
            timeout=9.0,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return []

@app.get("/nearby-hospitals")
async def nearby_hospitals(
    lat: float | None = None,
    lon: float | None = None,
    query: str | None = None,
    specialty: str = "all",
):
    if (lat is None or lon is None) and not (query and query.strip()):
        raise HTTPException(status_code=400, detail="Provide either GPS coordinates (lat, lon) or a city/area query.")

    location_label = (query or "").strip()
    async with httpx.AsyncClient(timeout=12.0) as client:
        if lat is None or lon is None:
            geo = await _nominatim_geocode(client, location_label)
            if not geo:
                raise HTTPException(status_code=404, detail=f"Could not find location '{location_label}'. Try adding city or state.")
            lat, lon, resolved_name = geo
            location_label = ", ".join([s.strip() for s in resolved_name.split(",")[:3] if s.strip()])
        elif not location_label:
            location_label = await _nominatim_reverse(client, lat, lon)

        # Fetch from Overpass + Nominatim bounded search concurrently
        overpass_task = _query_overpass(client, lat, lon, radius_m=12000)
        nom_cancer = _query_nominatim_places(client, lat, lon, "cancer hospital")
        nom_hosp = _query_nominatim_places(client, lat, lon, "hospital")
        nom_ent = _query_nominatim_places(client, lat, lon, "ENT hospital")
        nom_dental = _query_nominatim_places(client, lat, lon, "dental hospital")

        ov_els, c_rows, h_rows, e_rows, d_rows = await asyncio.gather(
            overpass_task, nom_cancer, nom_hosp, nom_ent, nom_dental
        )

    candidates: list[dict] = []

    for el in ov_els:
        tags = el.get("tags") or {}
        name = (tags.get("name") or tags.get("name:en") or "").strip()
        if not name:
            continue
        p_lat = el.get("lat") or (el.get("center") or {}).get("lat")
        p_lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if p_lat is None or p_lon is None:
            continue
        p_lat, p_lon = float(p_lat), float(p_lon)
        cat, spec_label = _classify_facility(name, tags)
        dist = _haversine_km(lat, lon, p_lat, p_lon)
        candidates.append({
            "name": name,
            "category": cat,
            "specialty": tags.get("healthcare:speciality") or spec_label,
            "address": _format_osm_address(tags),
            "phone": tags.get("phone") or tags.get("contact:phone") or tags.get("mobile"),
            "website": tags.get("website") or tags.get("contact:website"),
            "emergency": tags.get("emergency") == "yes",
            "distance_km": round(dist, 2),
            "lat": p_lat,
            "lon": p_lon,
        })

    for row in (c_rows + h_rows + e_rows + d_rows):
        name = (row.get("name") or "").strip()
        if not name:
            continue
        r_type = (row.get("type") or "").lower()
        r_class = (row.get("category") or row.get("class") or "").lower()
        if r_type not in ("hospital", "clinic", "dentist", "doctors") and r_class not in ("amenity", "healthcare"):
            continue
        p_lat, p_lon = float(row["lat"]), float(row["lon"])
        extra = row.get("extratags") or {}
        cat, spec_label = _classify_facility(name, extra, r_type)
        dist = _haversine_km(lat, lon, p_lat, p_lon)
        if dist > 35.0:
            continue
        candidates.append({
            "name": name,
            "category": cat,
            "specialty": extra.get("healthcare:speciality") or spec_label,
            "address": _format_osm_address(extra, row.get("display_name", "")),
            "phone": extra.get("phone") or extra.get("contact:phone"),
            "website": extra.get("website") or extra.get("contact:website"),
            "emergency": extra.get("emergency") == "yes",
            "distance_km": round(dist, 2),
            "lat": p_lat,
            "lon": p_lon,
        })

    # Deduplicate by normalized name (keep richest record) & filter non-hospital noise
    exclude_terms = ("blood bank", "pharmacy", "medical store", "chemist", "optical", "veterinary", "pet ")
    deduped: dict[str, dict] = {}
    for item in candidates:
        name_l = item["name"].lower()
        if any(t in name_l for t in exclude_terms):
            continue
        key = "".join(ch for ch in name_l if ch.isalnum())
        if len(key) < 3:
            continue
        existing = deduped.get(key)
        if not existing or _score_hospital(item) > _score_hospital(existing):
            deduped[key] = item

    results = list(deduped.values())
    spec_filter = (specialty or "all").lower()
    if spec_filter == "hospital":
        results = [r for r in results if r["category"] in ("cancer", "hospital")]
    elif spec_filter in ("cancer", "ent", "dental"):
        results = [r for r in results if r["category"] == spec_filter]

    from urllib.parse import quote_plus
    for item in results:
        q_str = f"{item['name']} {item['address'] or location_label}".strip()
        item["maps_url"] = f"https://www.google.com/maps/search/?api=1&query={quote_plus(q_str)}"
        item["directions_url"] = f"https://www.google.com/maps/dir/?api=1&destination={item['lat']},{item['lon']}"
        item["_rank"] = _score_hospital(item)

    results.sort(key=lambda x: x["_rank"], reverse=True)
    for item in results:
        item.pop("_rank", None)

    gmaps_all = f"https://www.google.com/maps/search/oral+cancer+hospital+ENT+dentist/@{lat},{lon},13z"
    return {
        "location_label": location_label,
        "lat": lat,
        "lon": lon,
        "count": len(results[:20]),
        "hospitals": results[:20],
        "google_maps_search_url": gmaps_all,
    }

# ---------------------------------------------------------------
# 10b. User accounts v2 — SQLite + PBKDF2 (stdlib only)
#      Adds mobile, age, profile photo + /update-profile.
# ---------------------------------------------------------------
DB_PATH = os.path.join(BASE_DIR, "sentry_users.db")

def _db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _init_db():
    conn = _db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL COLLATE NOCASE,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        mobile TEXT,
        age INTEGER,
        photo TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS sessions(
        token TEXT PRIMARY KEY,
        user_id INTEGER NOT NULL REFERENCES users(id),
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS screenings(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL REFERENCES users(id),
        overall_risk_level TEXT,
        overall_risk_score REAL,
        image_class TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    """)
    # Migrate v1 databases (adds missing columns, keeps existing users)
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
    if "mobile" not in cols: conn.execute("ALTER TABLE users ADD COLUMN mobile TEXT")
    if "age" not in cols:    conn.execute("ALTER TABLE users ADD COLUMN age INTEGER")
    if "photo" not in cols:  conn.execute("ALTER TABLE users ADD COLUMN photo TEXT")
    conn.commit()
    conn.close()

_init_db()

def _hash_pw(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()

def _create_session(user_id: int) -> str:
    token = secrets.token_hex(24)
    conn = _db()
    conn.execute("INSERT INTO sessions(token, user_id) VALUES(?, ?)", (token, user_id))
    conn.commit(); conn.close()
    return token

def _user_dict(row) -> dict:
    return {"id": row["id"], "name": row["name"], "email": row["email"],
            "mobile": row["mobile"], "age": row["age"], "photo": row["photo"]}

def get_current_user(authorization: str | None = Header(None)) -> dict | None:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    conn = _db()
    row = conn.execute("SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token = ?", (token,)).fetchone()
    conn.close()
    return _user_dict(row) if row else None

class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    mobile: str | None = None
    age: int | None = None

class LoginRequest(BaseModel):
    email: str
    password: str

class UserProfile(BaseModel):
    id: int
    name: str
    email: str
    mobile: str | None = None
    age: int | None = None
    photo: str | None = None

class AuthResponse(UserProfile):
    token: str

class ProfileUpdateRequest(BaseModel):
    name: str | None = None
    mobile: str | None = None
    age: int | None = None
    photo: str | None = None

@app.post("/register", response_model=AuthResponse)
def register(req: RegisterRequest):
    name, email = req.name.strip(), req.email.strip().lower()
    if not name or "@" not in email or "." not in email.split("@", 1)[-1]:
        raise HTTPException(400, "Please provide a valid name and email.")
    if len(req.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters.")
    if req.age is not None and not (1 <= req.age <= 120):
        raise HTTPException(400, "Please provide a valid age (1–120).")
    salt = secrets.token_hex(8)
    conn = _db()
    try:
        cur = conn.execute(
            "INSERT INTO users(name, email, salt, password_hash, mobile, age) VALUES(?, ?, ?, ?, ?, ?)",
            (name, email, salt, _hash_pw(req.password, salt), (req.mobile or "").strip() or None, req.age),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(409, "An account with this email already exists.")
    conn.close()
    return AuthResponse(token=_create_session(row["id"]), **_user_dict(row))

@app.post("/login", response_model=AuthResponse)
def login(req: LoginRequest):
    conn = _db()
    row = conn.execute("SELECT * FROM users WHERE email = ?", (req.email.strip().lower(),)).fetchone()
    conn.close()
    if not row or _hash_pw(req.password, row["salt"]) != row["password_hash"]:
        raise HTTPException(401, "Incorrect email or password.")
    return AuthResponse(token=_create_session(row["id"]), **_user_dict(row))

@app.get("/me", response_model=UserProfile)
def me(authorization: str | None = Header(None)):
    user = get_current_user(authorization)
    if not user: raise HTTPException(401, "Not logged in.")
    return user

@app.post("/update-profile", response_model=UserProfile)
def update_profile(req: ProfileUpdateRequest, authorization: str | None = Header(None)):
    user = get_current_user(authorization)
    if not user: raise HTTPException(401, "Not logged in.")
    if req.photo and len(req.photo) > 900_000:
        raise HTTPException(413, "Profile photo is too large.")
    if req.age is not None and not (1 <= req.age <= 120):
        raise HTTPException(400, "Please provide a valid age (1–120).")
    name = (req.name or user["name"]).strip() or user["name"]
    mobile = req.mobile.strip() if req.mobile is not None else user["mobile"]
    mobile = mobile or None
    conn = _db()
    conn.execute(
        "UPDATE users SET name = ?, mobile = ?, age = ?, photo = COALESCE(?, photo) WHERE id = ?",
        (name, mobile, req.age, req.photo, user["id"]),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone()
    conn.close()
    return _user_dict(row)

class HistoryEntry(BaseModel):
    overall_risk_level: str
    overall_risk_score: float
    image_class: str | None = None

@app.post("/history")
def add_history(entry: HistoryEntry, authorization: str | None = Header(None)):
    user = get_current_user(authorization)
    if not user: raise HTTPException(401, "Log in to save screening history.")
    conn = _db()
    conn.execute(
        "INSERT INTO screenings(user_id, overall_risk_level, overall_risk_score, image_class) VALUES(?, ?, ?, ?)",
        (user["id"], entry.overall_risk_level, entry.overall_risk_score, entry.image_class),
    )
    conn.commit(); conn.close()
    return {"status": "saved"}

@app.get("/history")
def get_history(authorization: str | None = Header(None)):
    user = get_current_user(authorization)
    if not user: raise HTTPException(401, "Not logged in.")
    conn = _db()
    rows = conn.execute(
        "SELECT overall_risk_level, overall_risk_score, image_class, created_at "
        "FROM screenings WHERE user_id = ? ORDER BY id DESC LIMIT 20", (user["id"],),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------
# 11. Run directly with `python main.py`
# ---------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)