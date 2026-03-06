"""
ingest.py — Personal Data Pipeline
MHI (Morphogenic Holographic Intelligence)

Feeds your personal data into the living MHI network.
Supported formats:
  - ChatGPT export  (conversations.json)
  - WhatsApp export (.txt chat export)
  - Plain text / markdown notes (.txt, .md)
  - Entire directories of text files

Builds a PersonalProfile: word frequency fingerprint that defines
your vocabulary, your patterns, your way of thinking.

Usage:
    python ingest.py --chatgpt conversations.json
    python ingest.py --whatsapp "chat.txt" --name "Aman"
    python ingest.py --notes journal.md
    python ingest.py --dir ~/Documents/notes/
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from grid import Grid
from memory import MemoryStore
import persistence


# ── PERSONAL PROFILE ──────────────────────────────────────────────────────────

class PersonalProfile:
    """
    Vocabulary fingerprint built from all ingested data.
    Captures the words, phrases, and patterns that define you.
    """
    STOP_WORDS = {
        "the","a","an","and","or","but","in","on","at","to","for","of",
        "is","it","i","you","we","he","she","they","this","that","was",
        "are","be","been","have","has","had","do","does","did","will",
        "would","could","should","with","from","by","as","if","so",
        "not","no","yes","ok","okay","um","uh","just","like","really",
        "get","got","can","my","your","me","him","her","us","them","its",
        "im","its","ive","id","ill","weve","theyre","dont","cant","wont",
    }

    def __init__(self, name: str = ""):
        self.name        = name
        self.word_counts = Counter()
        self.entry_count = 0
        self.char_count  = 0
        self.entries: list = []   # list of text chunks fed in

    def ingest_text(self, text: str):
        words = re.findall(r"\b[a-z']+\b", text.lower())
        filtered = [w for w in words
                    if w not in self.STOP_WORDS and len(w) > 2]
        self.word_counts.update(filtered)
        self.char_count  += len(text)
        self.entry_count += 1

    def top_words(self, n: int = 20) -> list:
        return [w for w, _ in self.word_counts.most_common(n)]

    def summary(self) -> str:
        total_unique = len(self.word_counts)
        top          = self.top_words(10)
        return (f"Profile: {self.entry_count} entries, "
                f"{self.char_count:,} chars, "
                f"{total_unique:,} unique words. "
                f"Top: {', '.join(top)}")

    def to_dict(self) -> dict:
        return {
            "name":        self.name,
            "word_counts": dict(self.word_counts.most_common(500)),
            "entry_count": self.entry_count,
            "char_count":  self.char_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PersonalProfile":
        p = cls(name=d.get("name", ""))
        p.word_counts = Counter(d.get("word_counts", {}))
        p.entry_count = d.get("entry_count", 0)
        p.char_count  = d.get("char_count",  0)
        return p

    def save(self, path: str = "mhi_profile.json"):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"[Ingest] Profile saved → {path}")

    @classmethod
    def load(cls, path: str = "mhi_profile.json") -> "PersonalProfile":
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ── PARSERS ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, max_len: int = 200) -> list:
    """Split long text into chunks for injection."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) < max_len:
            current += " " + s
        else:
            if current.strip():
                chunks.append(current.strip())
            current = s
    if current.strip():
        chunks.append(current.strip())
    return chunks


def parse_chatgpt(path: str) -> list:
    """Parse ChatGPT conversations.json export → list of text chunks."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    entries = []
    for convo in data:
        mapping = convo.get("mapping", {})
        for node in mapping.values():
            msg = node.get("message")
            if not msg:
                continue
            role    = msg.get("author", {}).get("role", "")
            content = msg.get("content", {})
            parts   = content.get("parts", []) if isinstance(content, dict) else []
            text    = " ".join(str(p) for p in parts if isinstance(p, str)).strip()
            if role == "user" and len(text) > 10:
                entries.append(text)

    print(f"[Ingest] ChatGPT: {len(entries)} user messages found")
    return entries


def parse_whatsapp(path: str, name: str = "") -> list:
    """Parse WhatsApp .txt export → list of messages from `name`."""
    pattern = re.compile(
        r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}(?:\s*[APap][Mm])?\s*-\s*(.+?):\s*(.+)$"
    )
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pattern.match(line.strip())
            if not m:
                continue
            sender, text = m.group(1).strip(), m.group(2).strip()
            if name and sender.lower() != name.lower():
                continue
            if len(text) > 5 and not text.startswith("<Media"):
                entries.append(text)

    print(f"[Ingest] WhatsApp: {len(entries)} messages from '{name or 'all'}'")
    return entries


def parse_text_file(path: str) -> list:
    """Parse a single .txt or .md file → list of text chunks."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    # Strip markdown headers/code blocks
    raw = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
    raw = re.sub(r"^#+\s*", "", raw, flags=re.MULTILINE)
    chunks = chunk_text(raw, max_len=250)
    print(f"[Ingest] File '{path}': {len(chunks)} chunks")
    return chunks


def parse_directory(dirpath: str) -> list:
    """Parse all .txt and .md files in a directory."""
    entries = []
    p = Path(dirpath)
    for f in sorted(p.rglob("*.txt")) + sorted(p.rglob("*.md")):
        try:
            entries.extend(parse_text_file(str(f)))
        except Exception as e:
            print(f"[Ingest] Skipped {f}: {e}")
    print(f"[Ingest] Directory '{dirpath}': {len(entries)} total chunks")
    return entries


# ── INJECTION ENGINE ──────────────────────────────────────────────────────────

def inject_into_mhi(entries: list, grid, memory_store: MemoryStore,
                    profile: PersonalProfile, batch_size: int = 5,
                    max_entries: int = 500):
    """
    Feed text entries into the living MHI network.
    Runs grid steps between batches so chemistry can settle.
    """
    total    = min(len(entries), max_entries)
    injected = 0

    print(f"[Ingest] Injecting {total} entries into network...")

    for i, text in enumerate(entries[:total]):
        if len(text.strip()) < 5:
            continue

        # Update personal profile vocabulary
        profile.ingest_text(text)

        # Break into smaller chunks for injection
        chunks = chunk_text(text, max_len=120) or [text[:120]]

        for chunk in chunks:
            try:
                grid.process_text(chunk, memory_store=memory_store)
            except Exception:
                pass

        injected += 1

        # Run grid steps between batches to let chemistry settle
        if injected % batch_size == 0:
            for _ in range(3):
                grid.step()

        if injected % 50 == 0:
            s = {z: 0 for z in range(3)}
            for (_, _, z) in grid.monads:
                s[z] = s.get(z, 0) + 1
            print(f"  [{injected}/{total}] Nodes: {len(grid.monads)} "
                  f"[L0={s[0]} L1={s[1]} L2={s[2]}]  "
                  f"Memories: {len(memory_store)}")

    print(f"[Ingest] Done. {injected} entries injected.")
    print(f"  {profile.summary()}")
    return injected


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MHI Personal Data Ingestion Pipeline"
    )
    parser.add_argument("--chatgpt",  metavar="FILE",
                        help="ChatGPT conversations.json export")
    parser.add_argument("--whatsapp", metavar="FILE",
                        help="WhatsApp .txt chat export")
    parser.add_argument("--name",     default="",
                        help="Your name in WhatsApp export")
    parser.add_argument("--notes",    metavar="FILE",
                        help="Single .txt/.md notes file")
    parser.add_argument("--dir",      metavar="DIR",
                        help="Directory of .txt/.md files")
    parser.add_argument("--max",      type=int, default=500,
                        help="Max entries to inject (default: 500)")
    parser.add_argument("--save",     default="mhi_save",
                        help="Save path prefix (default: mhi_save)")
    args = parser.parse_args()

    # ── Load or create brain ───────────────────────────────────────────────────
    if persistence.save_exists(args.save):
        print(f"[Ingest] Resuming existing brain: {persistence.save_info(args.save)}")
        grid, memory_store, _ = persistence.load(args.save)
    else:
        print("[Ingest] Starting fresh brain...")
        grid         = Grid(width=60, height=60, max_layers=3)
        memory_store = MemoryStore()

    # Load or create profile
    profile = PersonalProfile.load()
    if args.name:
        profile.name = args.name

    # ── Parse entries ──────────────────────────────────────────────────────────
    entries = []

    if args.chatgpt:
        entries.extend(parse_chatgpt(args.chatgpt))
    if args.whatsapp:
        entries.extend(parse_whatsapp(args.whatsapp, args.name))
    if args.notes:
        entries.extend(parse_text_file(args.notes))
    if args.dir:
        entries.extend(parse_directory(args.dir))

    if not entries:
        print("[Ingest] No input provided. Use --chatgpt, --whatsapp, --notes, or --dir")
        parser.print_help()
        return

    import random
    random.shuffle(entries)

    # ── Inject ─────────────────────────────────────────────────────────────────
    inject_into_mhi(entries, grid, memory_store, profile, max_entries=args.max)

    # ── Save everything ────────────────────────────────────────────────────────
    persistence.save(grid, memory_store, args.save)
    profile.save()
    print(f"[Ingest] Brain saved to '{args.save}'. Profile saved to 'mhi_profile.json'")


if __name__ == "__main__":
    main()
