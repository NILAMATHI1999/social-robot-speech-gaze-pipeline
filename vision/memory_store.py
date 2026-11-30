# memory_store.py - G3: conversation memory for SAVED people only (K ids, after a spoken yes)
# Idea from Fahad's memory_rag_store.py (lab Jetson): at the end of a conversation an LLM writes a short
# summary + "key: value" facts, appended per person to recaps.jsonl; next time they go into the prompt.
# Ours: linked to the Person ID (K1, K2 ...), JSON only (no FAISS: few people, few notes),
# sensitive topics filtered, deleted with "forget me" and on expiry.
# Files: <repo>/memory/<K id>/recaps.jsonl  (memory/ is in .gitignore; only this user can read it)
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "memory"
KEEP_RECAPS = 20        # older recaps are dropped
PROMPT_RECAPS = 3       # how many recent summaries go into the LLM prompt
SENSITIVE = re.compile(r"\b(health|ill\b|sick|disease|medic|diagnos|pregnan|religio|faith|church|mosque|temple|"
                       r"politic|vote|sexual|gender|ethnic|race\b|password|pin\b|bank|iban|credit card|address|"
                       r"phone|e-?mail|salary|income|criminal)", re.I)

RECAP_PROMPT = (
    "You write a memory note for a social robot about the conversation below with {name}.\n"
    "Reply with JSON only: {{\"summary\": \"1-2 short sentences\", \"facts\": {{\"key\": \"value\"}}}}.\n"
    "Facts: at most 5, short, only things {name} said about themself and would be happy to hear again "
    "(e.g. studies, hobby, favourite food, plans).\n"
    "Never store: health or medicine, religion, politics, sexuality, ethnicity, money, addresses, phone numbers, "
    "passwords, or anything about other people. If nothing is worth keeping, use an empty facts object.\n\n"
    "Conversation:\n{dialog}"
)


def recap_prompt(name, history):
    """history: [{"role": "user"|"assistant", "content": str}] -> prompt text for the LLM."""
    lines = [f"{'Person' if m['role'] == 'user' else 'Robot'}: {m['content']}" for m in history
             if m.get("role") in ("user", "assistant")]
    return RECAP_PROMPT.format(name=name, dialog="\n".join(lines[-40:]))


def parse_recap(text):
    """LLM reply -> (summary, facts); (None, {}) if it is not usable JSON."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None, {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, {}
    summary = str(data.get("summary", "")).strip()[:300] or None
    facts = data.get("facts", {}) if isinstance(data.get("facts"), dict) else {}
    return summary, facts
class MemoryStore:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)                         # folder only for this user

    def _file(self, kid):
        return self.root / kid / "recaps.jsonl"

    @staticmethod
    def clean_facts(facts):
        """Drop sensitive or too long facts (second safety net after the LLM prompt rule)."""
        out = {}
        for k, v in list(facts.items())[:5]:
            k, v = str(k).strip()[:40], str(v).strip()[:80]
            if k and v and not SENSITIVE.search(k) and not SENSITIVE.search(v):
                out[k] = v
        return out

    def add(self, kid, summary, facts):
        """Append one recap for a saved person. Returns the stored record (None if nothing to store)."""
        facts = self.clean_facts(facts or {})
        if summary and SENSITIVE.search(summary):
            summary = None                                  # whole summary dropped, facts may stay
        if not summary and not facts:
            return None
        rec = {"date": datetime.now().isoformat(timespec="seconds"), "summary": summary, "facts": facts}
        f = self._file(kid)
        f.parent.mkdir(exist_ok=True)
        os.chmod(f.parent, 0o700)
        recs = (self.recaps(kid) + [rec])[-KEEP_RECAPS:]
        tmp = f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in recs))
        os.chmod(tmp, 0o600)                                # file only readable by you
        tmp.replace(f)                                      # replace in one step (no half-written file)
        return rec

    def recaps(self, kid):
        f = self._file(kid)
        if not f.exists():
            return []
        out = []
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:                   # damaged line: skip, do not crash
                continue
        return out
    def facts(self, kid):
        """All facts of a person, newest value wins."""
        merged = {}
        for r in self.recaps(kid):
            merged.update(r.get("facts", {}))
        return merged

    def prompt_text(self, kid, name):
        """Text for the LLM system prompt when a known person arrives ('' if no memory)."""
        recs = [r for r in self.recaps(kid) if r.get("summary")][-PROMPT_RECAPS:]
        facts = self.facts(kid)
        if not recs and not facts:
            return ""
        parts = [f"You have met {name} before."]
        if recs:
            parts.append("Earlier conversations: " + " ".join(f"({r['date'][:10]}) {r['summary']}" for r in recs)) # adds each summary with its date, e.g. (2026-11-27) Anna talked about her exam.
        if facts:
            parts.append("Known facts: " + "; ".join(f"{k}: {v}" for k, v in facts.items()))
        parts.append("Use this naturally and briefly, do not list it.") # tells the LLM how to use it: mention one thing naturally, don't read out everything
        return "\n".join(parts)

    def forget(self, kid):
        """'Forget me': delete all memory of this person."""
        d = self.root / kid
        if d.exists():
            shutil.rmtree(d)
            return True
        return False

    def cleanup(self, valid_kids):
        """Delete memory of people who are no longer saved (expired or forgotten). Returns the deleted ids."""
        gone = [d.name for d in self.root.iterdir() if d.is_dir() and d.name not in set(valid_kids)]
        for kid in gone:
            shutil.rmtree(self.root / kid)
        return gone