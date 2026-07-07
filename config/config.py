"""
Central configuration for DomainGPT.
"""

import os

# ---------------------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------------------
# The key is read from an environment variable / Streamlit secret named
# GEMINI_API_KEY. Never hard-code the key here.
GEMINI_MODEL = "gemini-3.5-flash"          # current GA flash model (fast + capable)
GEMINI_MODEL_FALLBACK = "gemini-2.5-flash" # stable fallback if primary errors

# ---------------------------------------------------------------------------
# Embeddings / Vector store
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 5

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# ---------------------------------------------------------------------------
# Supported IT / Technology domains
# ---------------------------------------------------------------------------
# key   -> internal id / folder name (no spaces)
# label -> shown in the UI
# icon  -> emoji shown in the UI
DOMAINS = {
    "data_science":     {"label": "Data Science",        "icon": "📊"},
    "ai_ml":            {"label": "AI / Machine Learning","icon": "🤖"},
    "web_dev":          {"label": "Web Development",      "icon": "🌐"},
    "cyber_security":   {"label": "Cyber Security",       "icon": "🛡️"},
    "cloud_computing":  {"label": "Cloud Computing",      "icon": "☁️"},
    "devops":           {"label": "DevOps",                "icon": "⚙️"},
    "java":             {"label": "Java",                  "icon": "☕"},
    "python":           {"label": "Python",                "icon": "🐍"},
    "dsa":              {"label": "DSA (Data Structures & Algorithms)", "icon": "🧩"},
    "system_design":    {"label": "System Design",         "icon": "🏗️"},
    "mobile_dev":       {"label": "Mobile App Development","icon": "📱"},
    "databases":        {"label": "Databases / SQL",       "icon": "🗄️"},
    "networking":       {"label": "Computer Networks",     "icon": "📡"},
    "blockchain":       {"label": "Blockchain / Web3",     "icon": "⛓️"},
}

# ---------------------------------------------------------------------------
# Learning modes
# ---------------------------------------------------------------------------
MODES = {
    "tutor":     {"label": "🧑‍🏫 Tutor Mode",     "desc": "Clear, simple explanations"},
    "interview": {"label": "🎤 Interview Mode",   "desc": "Answer like an interviewer would expect"},
    "quiz":      {"label": "📝 Quiz Mode",        "desc": "Generate MCQs on the topic"},
    "coding":    {"label": "💻 Coding Mode",      "desc": "Generate code examples"},
    "notes":     {"label": "🗒️ Notes Mode",       "desc": "Short, exam-ready notes"},
    "roadmap":   {"label": "🗺️ Roadmap Mode",     "desc": "Step-by-step learning roadmap"},
}

APP_TITLE = "DomainGPT — AI Career Learning Assistant"
APP_TAGLINE = "Select your IT domain → Ask questions → Get AI-powered answers from trusted resources."
