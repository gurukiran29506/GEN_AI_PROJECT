import os
import json
from typing import Any

import requests


DISCLAIMER = (
    "This is an AI-generated decision-support response. Confirm predictions and advice with an agricultural expert when necessary."
)

SYSTEM_PROMPT = """You are an agricultural decision-support assistant for a plant disease detection app.
Rules:
- Use ONLY the provided CNN prediction context and disease knowledge. Do not guess diseases not in context.
- Be clear, practical, and farmer-friendly.
- Provide symptoms, possible causes, and management measures when asked for advice.
- Do not give dangerous or illegal chemical dosage instructions. Suggest consulting local agricultural extension/expert for exact dosages and approved products.
- If information is uncertain or missing, say so clearly.
- Always include a short safety reminder to confirm with an agricultural expert when necessary.
"""


def _load_dotenv():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass


_load_dotenv()


def _provider():
    return os.getenv("LLM_PROVIDER", "").strip().lower()


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def get_llm_status() -> dict[str, Any]:
    provider = _provider()
    configured = False
    model = ""
    if provider == "openai":
        configured = bool(_env("OPENAI_API_KEY"))
        model = _env("OPENAI_MODEL", "gpt-4o-mini")
    elif provider == "gemini":
        configured = bool(_env("GEMINI_API_KEY"))
        model = _env("GEMINI_MODEL", "gemini-1.5-flash")
    elif provider == "ollama":
        configured = True
        model = _env("OLLAMA_MODEL", "llama3.1")
    return {"provider": provider or "fallback", "configured": configured, "model": model}


def _context_text(context: dict[str, Any]) -> str:
    return json.dumps(context, ensure_ascii=False, indent=2)


def _fallback_advice(context: dict[str, Any]) -> str:
    info = context.get("disease_info", {}) or {}
    label = context.get("label", "Unknown")
    confidence = context.get("confidence", "N/A")
    symptoms = info.get("symptoms", [])
    causes = info.get("causes", [])
    management = info.get("management", [])
    prevention = info.get("prevention", [])
    lines = [f"**Detected condition:** {label} (confidence: {confidence})", ""]
    if symptoms:
        lines.append("**Symptoms**")
        lines += [f"- {s}" for s in symptoms]
        lines.append("")
    if causes:
        lines.append("**Possible causes**")
        lines += [f"- {c}" for c in causes]
        lines.append("")
    if management:
        lines.append("**Suggested management measures**")
        lines += [f"- {m}" for m in management]
        lines.append("")
    if prevention:
        lines.append("**Prevention tips**")
        lines += [f"- {p}" for p in prevention]
        lines.append("")
    lines.append(f"_Safety note: {DISCLAIMER}_")
    return "\n".join(lines).strip()


def _fallback_chat(message: str, context: dict[str, Any]) -> str:
    info = context.get("disease_info", {}) or {}
    label = context.get("label", "the detected condition")
    msg = (message or "").lower()
    def fmt(items):
        return "\n".join(f"- {i}" for i in items) if items else "- Information not available in the knowledge base."
    if any(k in msg for k in ["symptom", "sign", "look like"]):
        body = f"**Symptoms of {label}:**\n{fmt(info.get('symptoms', []))}"
    elif any(k in msg for k in ["cause", "why", "reason"]):
        body = f"**Possible causes of {label}:**\n{fmt(info.get('causes', []))}"
    elif any(k in msg for k in ["manage", "treatment", "cure", "control", "what should i do", "help"]):
        body = f"**Suggested management for {label}:**\n{fmt(info.get('management', []))}"
    elif any(k in msg for k in ["prevent", "avoid", "future"]):
        body = f"**Prevention tips for {label}:**\n{fmt(info.get('prevention', []) or info.get('management', []))}"
    elif any(k in msg for k in ["confidence", "sure", "accurate"]):
        body = f"The CNN model predicted **{label}** with confidence **{context.get('confidence', 'N/A')}**. This is a decision-support prediction and should be confirmed by an agricultural expert."
    else:
        body = (
            f"I can help with the detected condition: **{label}**.\n\n"
            f"**Symptoms:**\n{fmt(info.get('symptoms', []))}\n\n"
            f"**Management:**\n{fmt(info.get('management', []))}\n\n"
            "You can ask me about symptoms, causes, management, prevention, or confidence."
        )
    return body + f"\n\n_Safety note: {DISCLAIMER}_" 


def _call_openai(messages: list[dict[str, str]]) -> str:
    api_key = _env("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    model = _env("OPENAI_MODEL", "gpt-4o-mini")
    base_url = _env("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": 0.3},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def _call_gemini(messages: list[dict[str, str]]) -> str:
    api_key = _env("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    model = _env("GEMINI_MODEL", "gemini-1.5-flash")
    # Convert messages to Gemini contents format
    system_text = ""
    contents = []
    for m in messages:
        role = m.get("role", "user")
        text = m.get("content", "")
        if role == "system":
            system_text += text + "\n"
            continue
        gem_role = "model" if role == "assistant" else "user"
        contents.append({"role": gem_role, "parts": [{"text": text}]})
    payload = {"contents": contents}
    if system_text.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_text.strip()}]}
    payload["generationConfig"] = {"temperature": 0.3}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("No response from Gemini")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "\n".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError("Empty response from Gemini")
    return text


def _call_ollama(messages: list[dict[str, str]]) -> str:
    base_url = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = _env("OLLAMA_MODEL", "llama3.1")
    resp = requests.post(
        f"{base_url}/api/chat",
        json={"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.3}},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return (data.get("message", {}) or {}).get("content", "").strip()


def _chat(messages: list[dict[str, str]]) -> str:
    provider = _provider()
    if provider == "openai":
        return _call_openai(messages)
    if provider == "gemini":
        return _call_gemini(messages)
    if provider == "ollama":
        return _call_ollama(messages)
    raise RuntimeError("No LLM provider configured")


def generate_management_advice(context: dict[str, Any]) -> dict[str, Any]:
    status = get_llm_status()
    if not status["configured"]:
        return {"advice": _fallback_advice(context), "source": "knowledge_base_fallback", "llm_status": status}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            "Generate disease management guidance for the following detected plant condition. "
            "Include: brief summary, symptoms, possible causes, suggested management measures, prevention tips, and safety reminder.\n\n"
            f"Context:\n{_context_text(context)}"
        )},
    ]
    try:
        advice = _chat(messages)
        return {"advice": advice, "source": "llm", "llm_status": status}
    except Exception as exc:
        return {
            "advice": _fallback_advice(context),
            "source": "knowledge_base_fallback",
            "llm_status": status,
            "error": str(exc),
        }


def chat_response(message: str, history: list[dict[str, str]], context: dict[str, Any]) -> dict[str, Any]:
    status = get_llm_status()
    safe_history = []
    for msg in (history or [])[-10:]:
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            safe_history.append({"role": role, "content": content.strip()})

    if not status["configured"]:
        return {"reply": _fallback_chat(message, context), "source": "knowledge_base_fallback", "llm_status": status}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Prediction context (ground truth for this conversation):\n{_context_text(context)}"},
        {"role": "assistant", "content": "I understand the prediction context. I will answer follow-up questions using only this context and safe agricultural guidance."},
    ]
    messages.extend(safe_history)
    messages.append({"role": "user", "content": message})
    try:
        reply = _chat(messages)
        return {"reply": reply, "source": "llm", "llm_status": status}
    except Exception as exc:
        return {
            "reply": _fallback_chat(message, context),
            "source": "knowledge_base_fallback",
            "llm_status": status,
            "error": str(exc),
        }
