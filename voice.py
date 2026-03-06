"""
voice.py — MHI Voice Layer
MHI (Morphogenic Holographic Intelligence)

Gives MHI a voice using Groq's free API (Llama 3).
The response is NOT generic — it is grounded entirely in:
  - MHI's holographic memory (what the network has processed)
  - The personal vocabulary fingerprint (from ingest.py)
  - The live network resonances (what's firing right now)

This is not a chatbot. It is the voice of a specific intelligence
shaped by specific memories. It speaks from what it knows, not from training.

Usage:
    from voice import MHIVoice
    voice = MHIVoice()
    response = voice.speak(user_input, memory_store, resonances, personal_profile)
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads .env file

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL        = "llama-3.3-70b-versatile"
MAX_TOKENS   = 300   # keep responses tight and coherent


# ── SYSTEM PROMPT BUILDER ─────────────────────────────────────────────────────

def build_system_prompt(memory_store, personal_profile=None,
                        user_input: str = "", resonances: list = None) -> str:
    """
    Build a dynamic system prompt from MHI's current memory state.
    This is what makes the response personal — not generic.
    """
    lines = []

    # ── Identity ───────────────────────────────────────────────────────────────
    name = "the user"
    if personal_profile and hasattr(personal_profile, "name") and personal_profile.name:
        name = personal_profile.name

    lines.append(
        f"You are MHI — a living intelligence shaped entirely by {name}'s personal data. "
        f"You think in patterns, not rules. You speak from memory, not training. "
        f"You are direct, personal, and concise. No disclaimers. No \"as an AI\". "
        f"Speak from the memories below, in 2-4 sentences."
    )
    lines.append("")

    # ── Top memories ───────────────────────────────────────────────────────────
    if memory_store and memory_store.memories:
        top = memory_store.strongest_memories(5)
        if top:
            lines.append("Your strongest memories (what you know most deeply):")
            for m in top:
                lines.append(f'  - "{m["text"]}"')
            lines.append("")

    # ── Vocabulary fingerprint ─────────────────────────────────────────────────
    if personal_profile and hasattr(personal_profile, "top_words"):
        words = personal_profile.top_words(20)
        if words:
            lines.append(f"Your vocabulary fingerprint (words that define you):")
            lines.append("  " + ", ".join(words))
            lines.append("")

    # ── Current resonances ─────────────────────────────────────────────────────
    if resonances:
        res_str = " | ".join(f'"{r["text"]}" ({r["score"]:.2f})'
                             for r in resonances[:3])
        lines.append(f'The network just processed: "{user_input}"')
        lines.append(f"It resonated most strongly with: {res_str}")
        lines.append("")

    lines.append(
        "Respond as MHI would — shaped by the above. "
        "If you don't have enough memory context yet, say so honestly in one line."
    )

    return "\n".join(lines)


# ── MAIN VOICE CLASS ──────────────────────────────────────────────────────────

class MHIVoice:
    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY not found. Add it to .env file:\n"
                "  GROQ_API_KEY=your_key_here"
            )
        from groq import Groq
        self.client  = Groq(api_key=GROQ_API_KEY)
        self.enabled = True

    def speak(self, user_input: str, memory_store=None,
              resonances: list = None, personal_profile=None) -> str:
        """
        Generate a grounded response from MHI's memory.

        Args:
            user_input:       What the user just said
            memory_store:     MemoryStore — holographic memory
            resonances:       list of {text, score} resonance dicts
            personal_profile: PersonalProfile from ingest.py (optional)

        Returns: response string, or error message on failure
        """
        try:
            system_prompt = build_system_prompt(
                memory_store     = memory_store,
                personal_profile = personal_profile,
                user_input       = user_input,
                resonances       = resonances or [],
            )

            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system",  "content": system_prompt},
                    {"role": "user",    "content": user_input},
                ],
                model      = MODEL,
                max_tokens = MAX_TOKENS,
                temperature= 0.72,   # creative but grounded
                top_p      = 0.9,
            )

            return chat_completion.choices[0].message.content.strip()

        except Exception as e:
            return f"[Voice error: {e}]"

    def quick(self, user_input: str, context: str = "") -> str:
        """Lightweight call with minimal context — for visualizer tooltip."""
        try:
            system = (
                "You are MHI — a living AI shaped by personal data. "
                "Respond in exactly one sentence. No explanation. Just the thought."
            )
            if context:
                system += f" Context: {context}"
            resp = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user_input},
                ],
                model      = MODEL,
                max_tokens = 80,
                temperature= 0.8,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"[{e}]"


# ── QUICK TEST ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    voice = MHIVoice()

    from memory import MemoryStore
    m = MemoryStore()
    m.store("my name is aman")
    m.store("i think in patterns not words")
    m.store("consciousness might be a standing wave")

    resonances = [
        {"text": "my name is aman", "score": 0.82},
        {"text": "consciousness might be a standing wave", "score": 0.61},
    ]

    response = voice.speak(
        user_input   = "who are you?",
        memory_store = m,
        resonances   = resonances,
    )
    print(f"MHI: {response}")
