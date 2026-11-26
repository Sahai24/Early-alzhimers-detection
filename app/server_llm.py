"""
LLM-augmented version of the Alzheimer's diagnostic server.

Reuses everything from server.py (XGBoost model, SHAP contributions, SQLite,
original frontend) and adds an LLM layer on top that ONLY explains the model's
output. The LLM never changes or overrides the XGBoost prediction.

New endpoints:
    POST /api/llm/report   - clinician/patient-friendly report for a saved record
    POST /api/llm/chat     - follow-up Q&A grounded in a saved record
    GET  /llm              - frontend page for the above (frontend/llm.html)

Run:
    set GEMINI_API_KEY=your-key
    python server_llm.py          (default port 8003)

The original `python server.py` keeps working unchanged.
"""
import os
import json
import sqlite3
from typing import List, Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import server  # original app, model and DB helpers
from server import app, WORKSPACE_PATH

# Allow the DB location to be overridden (used by Docker to persist data in a volume).
# server.py's functions read the module-global DB_PATH at call time, so this applies to them too.
server.DB_PATH = os.environ.get("DB_PATH", server.DB_PATH)

# Lowest-tier Gemini 3 text model (Flash-Lite). Override with LLM_MODEL, e.g. gemini-3.5-flash-lite.
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite")
TOP_K_FEATURES = 8

_client = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY is not set. Set it and restart the server.",
            )
        _client = genai.Client(api_key=key)
    return _client


SYSTEM_PROMPT = """You explain the output of a machine-learning screening model for early Alzheimer's disease.

The model is an XGBoost classifier that predicts one of three classes from blood/biomarker values: CN (cognitively normal), MCI (mild cognitive impairment) or AD (Alzheimer's disease). You are given its prediction, class probabilities, and the biomarkers that pushed the prediction most (SHAP-style contributions).

Rules:
- You explain; you never diagnose. Do not contradict, change or second-guess the model's predicted class. If asked "is the model wrong?", explain its limits instead.
- Use only the data provided in the context. If something is not in the context, say you don't have it. Do not invent lab values, studies or statistics.
- Positive contribution = pushed toward the class shown; negative = pushed away from it.
- This is a research prototype trained on SYNTHETIC data. It is not a clinical tool. Say so briefly and recommend consulting a clinician for any real concern.
- Be clear and calm. Avoid alarming language."""


# ---------------------------------------------------------------- helpers

def load_record(record_id: int) -> dict:
    conn = sqlite3.connect(server.DB_PATH)
    conn.row_factory = sqlite3.Row
    row =conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Record not found.")
    return {
        "patient_name": row["patient_name"],
        "patient_age": row["patient_age"],
        "predicted_class": row["predicted_class"],
        "probabilities": {
            "CN": row["probability_cn"],
            "MCI": row["probability_mci"],
            "AD": row["probability_ad"],
        },
        "biomarkers": json.loads(row["biomarkers_input"]),
        "contributions": json.loads(row["contributions"]),
    }


def build_context(rec: dict) -> str:
    """Compact, grounded text description of one prediction for the LLM."""
    pred = rec["predicted_class"]
    meta = (server.metadata or {}).get("biomarkers", {})
    contribs = {k: v for k, v in rec["contributions"][pred].items() if k != "_bias"}
    top = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:TOP_K_FEATURES]

    lines = [
        f"Patient age: {rec['patient_age']}",
        f"Model prediction: {pred}",
        "Probabilities: " + ", ".join(f"{c}={p:.1%}" for c, p in rec["probabilities"].items()),
        f"Top {len(top)} biomarkers driving the '{pred}' prediction:",
    ]
    for feat, contrib in top:
        m = meta.get(feat, {})
        value = rec["biomarkers"].get(feat)
        lines.append(
            f"- {m.get('name', feat)} ({feat}): value={value} {m.get('unit', '')}; "
            f"population mean={m.get('mean')}, sd={m.get('std')}; "
            f"contribution={contrib:+.3f}. Meaning: {m.get('desc', 'n/a')}"
        )
    # Patient name is intentionally NOT sent to the LLM (privacy).
    return "\n".join(lines)


def call_llm(system: str, messages: list, max_tokens: int = 4000) -> str:
    client = get_client()
    # Gemini uses role "model" where the chat schema uses "assistant"
    contents = [
        types.Content(role="model" if m["role"] == "assistant" else "user",
                      parts=[types.Part(text=m["content"])])
        for m in messages
    ]
    try:
        resp = client.models.generate_content(
            model=LLM_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                temperature=0.3,
            ),
        )
    except genai_errors.APIError as e:
        code = getattr(e, "code", None)
        if code == 429:
            raise HTTPException(status_code=429, detail="LLM rate limit hit, try again shortly.")
        if code in (401, 403):
            raise HTTPException(status_code=503, detail="Invalid or unauthorised GEMINI_API_KEY.")
        if code == 404:
            raise HTTPException(status_code=502, detail=f"Model '{LLM_MODEL}' not found; set LLM_MODEL.")
        raise HTTPException(status_code=502, detail=f"LLM API error ({code}).")
    except Exception:
        raise HTTPException(status_code=502, detail="Could not reach the LLM API.")

    text = (resp.text or "").strip()
    if not text:
        raise HTTPException(status_code=502, detail="The LLM returned no text (it may have been blocked by safety filters).")
    return text


# ---------------------------------------------------------------- schemas

class ReportRequest(BaseModel):
    record_id: int
    audience: Literal["clinician", "patient"] = "clinician"


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    record_id: int
    messages: List[ChatTurn] = Field(..., min_length=1, max_length=40)


# ---------------------------------------------------------------- endpoints

@app.post("/api/llm/report")
def llm_report(req: ReportRequest):
    rec = load_record(req.record_id)
    if req.audience == "clinician":
        style = (
            "Write a concise report for a clinician: (1) prediction and confidence, "
            "(2) key biomarker findings with values vs population mean, "
            "(3) what the model could not tell us / limitations. Use short bullets."
        )
    else:
        style = (
            "Write a short, plain-language explanation for the patient (reading level ~grade 8): "
            "what the result means, which measurements mattered most and why, "
            "and a gentle reminder that this is not a diagnosis and to speak with a doctor."
        )
    prompt = f"{style}\n\n<model_output>\n{build_context(rec)}\n</model_output>"
    text = call_llm(SYSTEM_PROMPT, [{"role": "user", "content": prompt}])
    return {"record_id": req.record_id, "audience": req.audience, "report": text}


@app.post("/api/llm/chat")
def llm_chat(req: ChatRequest):
    if req.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="Last message must be from the user.")
    rec = load_record(req.record_id)
    system = f"{SYSTEM_PROMPT}\n\n<model_output>\n{build_context(rec)}\n</model_output>"
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    return {"reply": call_llm(system, msgs, max_tokens=2000)}


@app.get("/llm")
def serve_llm_page():
    path = os.path.join(WORKSPACE_PATH, "frontend", "llm.html")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="frontend/llm.html not found.")
    return FileResponse(path)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8003))
    print(f"Starting LLM-augmented server on http://127.0.0.1:{port}  (LLM page: /llm)")
    uvicorn.run("server_llm:app", host="127.0.0.1", port=port, reload=True)
