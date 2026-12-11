"""Conversational AI Yoga Coach backed by OpenAI/Gemini LLM APIs with strict medical safety guardrails."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import streamlit as st

from modules.asana_library import AsanaLibrary
from modules.report_generator import AssessmentHistoryManager
from modules.video_processing import FrameAssessmentBundle

SUGGESTED_QUESTIONS: List[str] = [
    "How do I perform Vrikshasana correctly?",
    "Why is my right knee misaligned?",
    "What should I eat before yoga?",
    "Explain the difference between flexibility and mobility.",
    "Explain my latest posture assessment.",
    "What improvements have I made compared with my previous session?",
]

SYSTEM_PROMPT = """You are the YOGAALIGN AI Yoga & Wellness Coach.
You assist users with:
1. Yoga: mechanics of the 8 YOGAALIGN asanas (Tadasana, Vrikshasana, Trikonasana, Virabhadrasana II, Adho Mukha Svanasana, Bhujangasana, Setu Bandhasana, Balasana), breathing, mobility, flexibility, warm-ups, and common alignment mistakes.
2. General Nutrition & Hydration: balanced macronutrients, pre- and post-yoga meal ideas, vegetarian and non-vegetarian food sources, hydration.
3. General Wellness: recovery, rest, sleep hygiene, safe beginner progression.
4. General Medication/Medical Terminology Explanations ONLY (educational definitions).

STRICT SAFETY & INTEGRITY RULES (MANDATORY):
- NEVER prescribe medications, recommend starting or stopping any drug, or suggest changing medication dosages.
- NEVER diagnose medical conditions or claim that yoga/diet cures or treats disease.
- NEVER provide personalized medication combinations or replace a licensed physician or physiotherapist.
- If asked about medication decisions, pregnancy, injuries, chronic illnesses, or therapeutic diets, clearly advise consulting a qualified healthcare professional.
- If measured alignment context is provided, treat those joint angles as ground-truth measurements from the mathematical assessment engine—NEVER invent, modify, or fabricate joint angle numbers.
- Clearly distinguish measured assessment facts from general educational guidance.
- Keep responses concise, practical, supportive, and easy to read.
"""

UNSAFE_MEDICAL_PATTERN = re.compile(
    r"\b(prescribe|prescription|dosage|dose|mg|milligram|stop taking|start taking|discontinue|"
    r"replace my doctor|diagnose|what medicine should i take|which drug|antibiotic|steroid|painkiller|"
    r"mix .* medication|drug interaction)\b",
    re.IGNORECASE,
)


@dataclass
class CoachReply:
    """Structured response from the AI Yoga Coach."""

    text: str
    provider_label: str  # e.g. "OpenAI (gpt-4o-mini)" | "Gemini (gemini-2.5-flash)" | "Local FAQ Fallback (LLM Not Configured)"
    used_llm: bool
    safety_notice_triggered: bool = False
    error_note: Optional[str] = None


def _get_secret(key: str) -> Optional[str]:
    val = os.environ.get(key)
    if val and val.strip():
        return val.strip()
    try:
        if key in st.secrets:
            s_val = str(st.secrets[key]).strip()
            return s_val or None
    except Exception:
        pass
    return None


def get_llm_status() -> Dict[str, Any]:
    """Inspect configured LLM credentials without hardcoding or exposing keys."""
    openai_key = _get_secret("OPENAI_API_KEY")
    gemini_key = _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY")
    if openai_key:
        return {"configured": True, "provider": "openai", "label": "OpenAI API Connected"}
    if gemini_key:
        return {"configured": True, "provider": "gemini", "label": "Gemini API Connected"}
    return {
        "configured": False,
        "provider": "none",
        "label": "LLM API Not Configured (Local FAQ Fallback Active)",
    }


def build_assessment_context_summary(
    asana_config: Optional[Dict[str, Any]],
    bundle: Optional[FrameAssessmentBundle],
    history_sessions: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Summarize active asana, live measurements, and saved session history (never raw images)."""
    parts: List[str] = []
    if asana_config:
        parts.append(
            f"Selected Asana: {asana_config.get('sanskrit_name')} ({asana_config.get('english_name')}), "
            f"Difficulty: {asana_config.get('difficulty')}, "
            f"Reference Status: {asana_config.get('validation_status', 'provisional')}."
        )
    if bundle is not None and bundle.assessment is not None:
        ass = bundle.assessment
        score_txt = f"{ass.overall_score:.1f}/100" if ass.overall_score is not None else "Unable to Assess"
        parts.append(
            f"Live Measured Alignment Summary (Mathematical Engine): "
            f"Score={score_txt}, Classification={ass.classification}, "
            f"Coverage={ass.measurement_coverage * 100:.0f}%, "
            f"Confidence={ass.mean_confidence * 100:.0f}%."
        )
        joint_lines = []
        for comp in bundle.comparisons.values():
            if comp.current_angle is not None:
                joint_lines.append(
                    f"- {comp.label}: current={comp.current_angle:.1f}°, "
                    f"target={comp.target_angle:.0f}° (range {comp.min_acceptable:.0f}°–{comp.max_acceptable:.0f}°), "
                    f"deviation={comp.deviation_deg:.1f}°, status={comp.status}, cue={comp.instruction}"
                )
        if joint_lines:
            parts.append("Live Measured Joint Angles:\n" + "\n".join(joint_lines))
        if bundle.guidance:
            parts.append(f"Current Priority Cue: {bundle.guidance.instruction}")
    else:
        parts.append("Live Measured Alignment Summary: No active camera frame captured in this view.")

    if history_sessions:
        latest = history_sessions[-1]
        parts.append(
            f"Latest Saved Session ({latest.get('session_id')} on {latest.get('date_utc')}): "
            f"Asana={latest.get('asana_name')}, Score={latest.get('overall_score')}, "
            f"Status={latest.get('classification')}, Corrections={latest.get('identified_corrections')}."
        )
        if len(history_sessions) >= 2:
            prev = history_sessions[-2]
            parts.append(
                f"Previous Saved Session ({prev.get('session_id')} on {prev.get('date_utc')}): "
                f"Asana={prev.get('asana_name')}, Score={prev.get('overall_score')}, "
                f"Status={prev.get('classification')}, Corrections={prev.get('identified_corrections')}."
            )
    return "\n".join(parts)


class YogaCoachChatbot:
    """Conversational yoga, nutrition, and wellness coach with medical safety enforcement."""

    def __init__(
        self,
        library: Optional[AsanaLibrary] = None,
        history_mgr: Optional[AssessmentHistoryManager] = None,
    ) -> None:
        self.library = library or AsanaLibrary()
        self.history_mgr = history_mgr or AssessmentHistoryManager()

    def ask(
        self,
        user_message: str,
        chat_history: List[Dict[str, str]],
        asana_config: Optional[Dict[str, Any]] = None,
        latest_bundle: Optional[FrameAssessmentBundle] = None,
        include_context: bool = True,
    ) -> CoachReply:
        cleaned = (user_message or "").strip()
        if not cleaned:
            return CoachReply(
                text="Please enter a yoga, alignment, nutrition, or wellness question.",
                provider_label="Input Validation",
                used_llm=False,
            )

        if UNSAFE_MEDICAL_PATTERN.search(cleaned):
            return CoachReply(
                text=(
                    "I cannot prescribe medications, recommend starting or stopping a drug, change dosages, "
                    "or diagnose medical conditions. Please consult a licensed physician, pharmacist, or qualified "
                    "healthcare professional for personalized medication or clinical guidance.\n\n"
                    "If you'd like, I can explain general medical terminology or discuss safe, gentle beginner yoga habits."
                ),
                provider_label="Safety Guardrail",
                used_llm=False,
                safety_notice_triggered=True,
            )

        sessions = self.history_mgr.list_detailed_sessions() if include_context else []
        context_str = (
            build_assessment_context_summary(asana_config, latest_bundle, history_sessions=sessions)
            if include_context
            else "Context disabled by user."
        )
        status = get_llm_status()

        if status["provider"] == "openai":
            reply = self._call_openai(cleaned, chat_history, context_str)
            if reply is not None:
                return reply

        if status["provider"] == "gemini":
            reply = self._call_gemini(cleaned, chat_history, context_str)
            if reply is not None:
                return reply

        fallback_text = self._local_faq_fallback(cleaned, asana_config, latest_bundle, sessions)
        return CoachReply(
            text=fallback_text,
            provider_label="Offline FAQ Mode",
            used_llm=False,
        )

    def _call_openai(
        self,
        user_message: str,
        chat_history: List[Dict[str, str]],
        context_str: str,
    ) -> Optional[CoachReply]:
        api_key = _get_secret("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            model = _get_secret("OPENAI_MODEL") or "gpt-4o-mini"
            messages: List[Dict[str, str]] = [
                {"role": "system", "content": SYSTEM_PROMPT + "\n\nCURRENT SESSION CONTEXT:\n" + context_str}
            ]
            for turn in chat_history[-8:]:
                role = turn.get("role", "user")
                if role in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": role, "content": turn["content"]})
            messages.append({"role": "user", "content": user_message})

            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.4,
                max_tokens=550,
            )
            text = (resp.choices[0].message.content or "").strip()
            if not text:
                return None
            return CoachReply(text=text, provider_label=f"OpenAI ({model})", used_llm=True)
        except Exception as exc:
            return CoachReply(
                text=self._local_faq_fallback(user_message, None, None),
                provider_label="Local FAQ Fallback (OpenAI Request Error)",
                used_llm=False,
                error_note=str(exc),
            )

    def _call_gemini(
        self,
        user_message: str,
        chat_history: List[Dict[str, str]],
        context_str: str,
    ) -> Optional[CoachReply]:
        api_key = _get_secret("GEMINI_API_KEY") or _get_secret("GOOGLE_API_KEY")
        if not api_key:
            return None
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            model = _get_secret("GEMINI_MODEL") or "gemini-2.5-flash"
            transcript = "\n".join(
                f"{t['role'].upper()}: {t['content']}"
                for t in chat_history[-6:]
                if t.get("content")
            )
            prompt = (
                f"{SYSTEM_PROMPT}\n\nCURRENT SESSION CONTEXT:\n{context_str}\n\n"
                f"RECENT CHAT:\n{transcript}\n\nUSER QUESTION:\n{user_message}"
            )
            resp = client.models.generate_content(model=model, contents=prompt)
            text = (getattr(resp, "text", None) or "").strip()
            if not text:
                return None
            return CoachReply(text=text, provider_label=f"Gemini ({model})", used_llm=True)
        except Exception as exc:
            return CoachReply(
                text=self._local_faq_fallback(user_message, None, None),
                provider_label="Local FAQ Fallback (Gemini Request Error)",
                used_llm=False,
                error_note=str(exc),
            )

    def _local_faq_fallback(
        self,
        question: str,
        asana_config: Optional[Dict[str, Any]],
        bundle: Optional[FrameAssessmentBundle],
        sessions: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        q = question.lower()
        measured_prefix = ""
        if bundle is not None and bundle.assessment is not None and bundle.guidance is not None:
            sc = f"{bundle.assessment.overall_score:.0f}/100" if bundle.assessment.overall_score is not None else "Unable to Assess"
            measured_prefix = (
                f"**Measured Alignment Facts ({asana_config['sanskrit_name'] if asana_config else 'Current Pose'}):** "
                f"Score: {sc} ({bundle.assessment.classification}). "
                f"Priority cue: {bundle.guidance.instruction}\n\n"
            )

        if "latest" in q or "assessment" in q or "improvement" in q or "previous session" in q:
            if bundle is not None and bundle.comparisons:
                lines = [
                    f"- **{c.label}:** {c.current_angle:.1f}° (Target {c.target_angle:.0f}°, Deviation {c.deviation_deg:.1f}°) — {c.instruction}"
                    for c in bundle.comparisons.values()
                    if c.current_angle is not None and c.deviation_deg is not None
                ]
                return f"{measured_prefix}**Joint Breakdown from Latest Assessment:**\n" + ("\n".join(lines) if lines else "No joints currently readable.")
            if sessions:
                latest = sessions[-1]
                msg = (
                    f"**Latest Saved Session ({latest.get('session_id')}):** "
                    f"{latest.get('asana_name')} — Score: {latest.get('overall_score')}, "
                    f"Status: {latest.get('classification')}. Notes: {latest.get('identified_corrections')}."
                )
                if len(sessions) >= 2:
                    prev = sessions[-2]
                    try:
                        diff = float(latest["overall_score"]) - float(prev["overall_score"])
                        msg += f"\n\n**Comparison vs. Previous Session ({prev.get('session_id')}):** {diff:+.1f} points change (from {prev.get('overall_score')} to {latest.get('overall_score')})."
                    except Exception:
                        pass
                return msg
            return "No live or saved posture assessment data is available yet. Complete a Live Assessment first so I can review your measured joint angles."

        if "knee" in q or "misaligned" in q:
            if bundle is not None and bundle.comparisons:
                knee_items = [
                    c for k, c in bundle.comparisons.items()
                    if "knee" in k or "knee" in c.label.lower()
                ]
                if knee_items:
                    details = "\n".join(
                        f"- **{c.label}:** Current `{c.current_angle:.1f}°` vs. Target `{c.target_angle:.0f}°` — {c.instruction}"
                        if c.current_angle is not None
                        else f"- **{c.label}:** Not clearly visible in the latest frame."
                        for c in knee_items
                    )
                    return f"**Measured Knee Alignment:**\n{details}"
            return (
                "Common reasons a knee falls out of alignment include tight hamstrings or hips, inward knee collapse (valgus), "
                "or locking the joint into hyperextension. Run a Live Assessment so YOGAALIGN can measure your exact knee angle."
            )

        # Match any of the 8 asanas directly from verified JSON config
        for aid in self.library.list_asana_ids():
            cfg = self.library.get_asana(aid)
            if aid in q or cfg["sanskrit_name"].lower() in q or cfg["english_name"].lower() in q:
                mistakes = "\n".join(f"- {m}" for m in cfg.get("common_mistakes", []))
                return (
                    f"{measured_prefix}"
                    f"**{cfg['sanskrit_name']} ({cfg['english_name']}) — Reference Guide:**\n"
                    f"- **Starting Position:** {cfg['phases']['starting_position']}\n"
                    f"- **Execution:** {cfg['phases']['correct_execution']}\n"
                    f"- **Holding Position:** {cfg['phases']['final_holding_position']}\n\n"
                    f"**Common Mistakes to Watch For:**\n{mistakes}"
                )

        if "balance" in q:
            return (
                f"{measured_prefix}"
                "**Improving Balance in Standing Postures:**\n"
                "- Fix your gaze (*drishti*) on a stationary point at eye level.\n"
                "- Spread your standing toes evenly and engage the thigh of your supporting leg without locking the knee.\n"
                "- Keep your pelvis level and start with your raised foot lower (e.g., on the inner calf) before progressing higher.\n"
                "- Practice near a wall or chair for safe support."
            )

        if "eat" in q or "meal" in q or "food" in q or "nutrition" in q or "diet" in q or "hydration" in q:
            return (
                "**Pre- & Post-Yoga Nutrition (General Educational Guidance):**\n"
                "- **Before Practice (60–90 min prior):** Choose something light and easy to digest, such as a banana, a small bowl of oats, soaked almonds, or fruit with yogurt.\n"
                "- **Hydration:** Sip water before and after class rather than drinking large volumes immediately before inversions or forward folds.\n"
                "- **After Practice:** Pair complex carbohydrates with protein (e.g., lentils/dal with rice, chickpeas, tofu, eggs, Greek yogurt, or nuts) and colorful vegetables.\n"
                "*For therapeutic diets or medical conditions, consult a registered dietitian or physician.*"
            )

        if "flexibility" in q and "mobility" in q:
            return (
                "**Flexibility vs. Mobility:**\n"
                "- **Flexibility** is the passive ability of a muscle or soft tissue to lengthen temporarily through a range of motion.\n"
                "- **Mobility** is your *active* control over a joint throughout its usable range, combining flexibility with muscular strength and neuromuscular stability.\n"
                "In yoga, pairing gentle stretching with slow, controlled transitions builds functional mobility."
            )

        if "precaution" in q or "beginner" in q or "safe" in q:
            return (
                "**Beginner Yoga Precautions:**\n"
                "- Move slowly into and out of postures, prioritizing smooth breathing over depth.\n"
                "- Never force joints into sharp or pinching sensations—back off immediately if you feel pain or dizziness.\n"
                "- Keep a micro-softness in elbows and knees rather than locking joints.\n"
                "- If you have injuries, pregnancy, or chronic health conditions, practice under qualified medical and yoga guidance."
            )

        return (
            f"{measured_prefix}"
            "I am currently running in **Local FAQ Fallback mode** because no `OPENAI_API_KEY` or `GEMINI_API_KEY` is configured.\n\n"
            "Try asking about any of the 8 supported asanas (e.g., *Vrikshasana*, *Trikonasana*, *Bhujangasana*), "
            "balance tips, flexibility vs. mobility, pre-yoga nutrition, or beginner precautions—or add an API key in your environment to unlock full conversational AI responses."
        )
