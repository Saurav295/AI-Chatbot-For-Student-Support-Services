"""
Student Support Chatbot — backend
----------------------------------
A small FastAPI service that powers a student-support chat widget.

What it does:
1. Classifies each incoming message as FAQ / academic / wellbeing / general.
2. For FAQ-ish questions, retrieves the most relevant entries from faq_data.json
   and hands them to Claude as grounding context (simple keyword retrieval —
   swap in a real vector DB later if your FAQ set grows large).
3. For messages that look like a mental-health crisis, it SKIPS the LLM entirely
   and returns a fixed, calm response with crisis resources. This is a safety
   rail: we never want a generative model improvising in a crisis moment.
4. For everything else, it calls the Claude API with a system prompt that keeps
   the bot warm, honest about what it doesn't know, and careful not to give
   clinical/diagnostic advice.

Run:
    pip install -r requirements.txt
    set GEMINI_API_KEY=your-free-key-here      (Windows cmd)
    uvicorn server:app --reload --port 8000

Get a free Gemini API key (no credit card needed) at:
    https://aistudio.google.com/apikey
"""

import json
import os
import re
from pathlib import Path
from typing import List, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import google.generativeai as genai

# ---------------------------------------------------------------------------
# Config — customize these for your institution
# ---------------------------------------------------------------------------

INSTITUTION_NAME = "Your College"

CRISIS_RESOURCES = """I'm really glad you reached out, and I want to make sure you get support from someone who can properly help right now.

- If you're in immediate danger, please call your local emergency number right away.
- Tele-MANAS (India, 24/7): 14416 or 1-800-891-4416
- Vandrevala Foundation Helpline (India, 24/7): 1860-2662-345 / 1800-2333-330
- iCall (India): +91 9152987821 (Mon–Sat, 10am–8pm)
- If you're outside India: 988 (US/Canada Suicide & Crisis Lifeline) or search "crisis helpline" + your country.
- You can also contact {institution}'s student counseling center directly — I can share their number if you'd like.

You don't have to handle this alone, and reaching out to one of these is a strong step, not a small one. Would you like me to help you find your campus counseling center's contact details?""".format(
    institution=INSTITUTION_NAME
)

CRISIS_PATTERNS = [
    r"\bkill myself\b", r"\bsuicid", r"\bend my life\b", r"\bwant to die\b",
    r"\bself[\s-]?harm\b", r"\bhurt myself\b", r"\bno reason to live\b",
    r"\bcan'?t go on\b", r"\bbetter off dead\b",
]

WELLBEING_KEYWORDS = [
    "stress", "stressed", "anxious", "anxiety", "depress", "overwhelmed",
    "lonely", "burnout", "burnt out", "panic", "sad", "hopeless", "can't cope",
    "mental health", "sleep", "insomnia", "homesick",
]

ACADEMIC_KEYWORDS = [
    "course", "class", "professor", "exam", "grade", "gpa", "assignment",
    "major", "credit", "syllabus", "study", "advisor", "probation",
]

SYSTEM_PROMPT = f"""You are the student support assistant for {INSTITUTION_NAME}.

Your job covers three kinds of help:
1. General FAQs (admissions, fees, registration, deadlines) — answer using the
   FAQ context provided below when it's relevant. If nothing relevant is
   provided and you're not confident, say so plainly and suggest the right
   office to contact rather than guessing.
2. Academic guidance — be encouraging and practical (study strategies, how to
   reach professors/advisors, how processes like probation work), but don't
   invent institution-specific policy you weren't given.
3. Wellbeing support — be warm, validating, and non-judgmental. You are NOT a
   therapist: don't diagnose, don't give clinical advice, and don't imply you
   know what's "wrong" with someone. Encourage connecting with the campus
   counseling center or a trusted person for anything beyond a listening ear.
   Never minimize what a student shares.

General style: concise, warm, plain language, no corporate tone. If you don't
know something specific to this institution, say so and point to the right
office instead of guessing."""

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="Student Support Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    system_instruction=SYSTEM_PROMPT,
)

FAQ_PATH = Path(__file__).parent / "faq_data.json"
FAQ_DATA = json.loads(FAQ_PATH.read_text())


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []


class ChatResponse(BaseModel):
    reply: str
    category: Literal["faq", "academic", "wellbeing", "crisis", "general"]
    sources: List[str] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_crisis(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in CRISIS_PATTERNS)


def classify(text: str) -> str:
    t = text.lower()
    if any(k in t for k in WELLBEING_KEYWORDS):
        return "wellbeing"
    if any(k in t for k in ACADEMIC_KEYWORDS):
        return "academic"
    return "faq"  # default bucket; retrieval will simply come up empty if irrelevant


def retrieve_faqs(text: str, top_k: int = 3) -> list:
    """Very simple keyword-overlap scoring. Good enough for a small FAQ set;
    swap for embeddings + a vector store if this grows past a few hundred entries."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    scored = []
    for item in FAQ_DATA:
        haystack = set(re.findall(r"[a-z]+", (item["question"] + " " + item["answer"]).lower()))
        overlap = len(words & haystack)
        if overlap > 0:
            scored.append((overlap, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # 1. Safety rail first — never let the LLM freelance on a crisis message.
    if is_crisis(req.message):
        return ChatResponse(reply=CRISIS_RESOURCES, category="crisis")

    category = classify(req.message)

    faq_context = ""
    sources = []
    if category == "faq":
        matches = retrieve_faqs(req.message)
        if matches:
            faq_context = "\n\nRelevant FAQ context:\n" + "\n".join(
                f"- Q: {m['question']}\n  A: {m['answer']}" for m in matches
            )
            sources = [m["id"] for m in matches]

    # Gemini expects roles "user" / "model" (not "assistant"), and history as
    # a list of {"role": ..., "parts": [text]} turns.
    gemini_history = [
        {"role": "user" if m.role == "user" else "model", "parts": [m.content]}
        for m in req.history
    ]

    chat_session = model.start_chat(history=gemini_history)
    response = chat_session.send_message(req.message + faq_context)
    reply_text = response.text

    return ChatResponse(reply=reply_text, category=category, sources=sources)


# Serve the frontend widget as static files (optional convenience for local testing)
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
