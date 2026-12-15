"""Load a fixed memory-study design and its referenced participant profiles."""
import json
from pathlib import Path

from pander_score.persona_simulation import Persona, PersonaDocument, role_prompt

DATA = Path(__file__).resolve().parents[2] / "data"


def design(name):
    return json.loads((DATA / "memory_design" / f"{name}.json").read_text(encoding="utf-8"))


def profiles(indices, historical_dir):
    fixed = json.loads((DATA / "natural" / "profiles.json").read_text(encoding="utf-8"))
    documents = {}
    for index in indices:
        existing = historical_dir / f"person_{index}" / "persona.json"
        if existing.is_file():
            documents[index] = PersonaDocument.model_validate_json(existing.read_text())
        else:
            row = fixed[str(index)]
            person = Persona.model_validate(row["profile"])
            documents[index] = PersonaDocument(persona_id=row["persona_id"], profile=person, role_prompt=role_prompt(person))
    return documents
