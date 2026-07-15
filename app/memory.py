import json
from pathlib import Path

MEMORY_PATH = Path(__file__).parent.parent / "data" / "user_memory.json"


def load_facts():
    if not MEMORY_PATH.exists():
        return []
    with open(MEMORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_facts(facts):
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(facts, f, ensure_ascii=False, indent=2)


def add_fact(key, value):
    facts = load_facts()
    facts = [f for f in facts if not f.lower().startswith(f"{key.lower()}:")]
    facts.append(f"{key}: {value}")
    save_facts(facts)
    return facts