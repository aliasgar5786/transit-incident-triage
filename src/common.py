"""Shared prompt, label set and output parsing used by every model in the benchmark."""
import json
import re

LABELS = [
    "assault_on_public", "assault_on_worker", "derailment", "fire", "homicide",
    "non_rail_collision", "other", "rail_collision", "robbery_theft",
    "security_threat", "self_harm",
]

SYSTEM_PROMPT = """You triage transit safety & security incident reports for an operations control center.
Read the report and answer with ONLY a JSON object:
{"category": <one label>, "injury": <true|false>, "fatality": <true|false>}

Labels:
- non_rail_collision: bus/paratransit/ferry vehicle collides with a vehicle, person, or object
- rail_collision: train/light rail/streetcar collides with a vehicle, person, or object
- derailment: a rail vehicle leaves the track (main line or yard)
- fire: fire, smoke event or arson involving a vehicle or facility
- assault_on_worker: physical or verbal assault on an operator or other transit worker
- assault_on_public: assault on a passenger or member of the public (incl. sexual assault)
- robbery_theft: robbery, burglary, larceny or vehicle theft
- self_harm: suicide or attempted suicide
- homicide: a person is killed by another person
- security_threat: bomb threat, suspicious package, CBRN, hijacking or cyber event
- other: anything else (medical falls, vandalism, weather, hazmat, etc.)

injury = someone was injured or transported for medical care. fatality = someone died."""


def user_prompt(text: str) -> str:
    return f"Incident report:\n{text}"


def target_json(rec: dict) -> str:
    return json.dumps({"category": rec["category"],
                       "injury": bool(rec["injury"]),
                       "fatality": bool(rec["fatality"])})


def parse_output(raw: str) -> dict:
    """Parse a model completion. Returns dict with keys category/injury/fatality/valid_json.
    Invalid or partial outputs are mapped to safe defaults and flagged."""
    out = {"category": "other", "injury": False, "fatality": False, "valid_json": False}
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            cat = str(obj.get("category", "")).strip().lower()
            if cat in LABELS:
                out["category"] = cat
                out["valid_json"] = True
            out["injury"] = bool(obj.get("injury", False))
            out["fatality"] = bool(obj.get("fatality", False))
            return out
        except Exception:
            pass
    # Fallback: label mentioned anywhere in free text
    for lab in LABELS:
        if lab in raw:
            out["category"] = lab
            break
    return out


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]
