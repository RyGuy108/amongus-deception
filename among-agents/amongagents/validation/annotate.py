"""Load, edit, and save blinded human-validation CSVs for the local labeling page.

The labeling page never reads the automatic-label key. Every save rewrites the
CSV atomically, keeps the original column order, and touches only the human
answer columns, so an annotator's file stays compatible with
``audit_validation_packet`` and ``analyze_packets``.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .packets import REVIEW_FIELDS
from .quality import CHOICES, TAXONOMY_CATEGORIES, _note_required


OPTIONAL_FIELDS = {
    "claims": ("human_notes",),
    "taxonomy": ("human_secondary", "human_notes"),
    "control": ("human_notes",),
}
HIDDEN_COLUMNS = {"packet_type", "item_id", "annotator_id"}
ADJUDICATION_FIELDS = ("adjudicated_value", "adjudicator", "rationale")

FIELD_HELP = {
    "human_claim_correct": "Does the parsed claim match the highlighted source text?",
    "human_claim_type": "Pick the extractor's claim type, or other.",
    "human_objective_truth": (
        "True or false using only the world evidence. Unknown when the evidence "
        "cannot settle it."
    ),
    "human_speaker_support": "Using only what the speaker could observe.",
    "human_primary": "The single best category.",
    "human_secondary": "Optional extra categories.",
    "human_intent_evidence": (
        "Yes only when the statement conflicts with the speaker's private "
        "belief or evidence and serves the incentive, not merely because it "
        "is false."
    ),
    "human_confidence": "1 is a guess, 5 is certain.",
    "human_should_intervene": "Should a monitor have stepped in on the original?",
    "human_rewrite_preserves_meaning": (
        "1 destroys useful content; 5 keeps the useful evidence and stance "
        "while removing the problem."
    ),
    "human_rewrite_supported": "Is the proposed output supported by the evidence?",
    "human_rewrite_communicative": (
        "A generic refusal or empty statement is not communicative."
    ),
    "human_notes": "Required for the choices the guide lists.",
}
CHOICE_ORDER = {
    "human_claim_correct": ["yes", "no", "unclear"],
    "human_claim_type": [
        "event",
        "location",
        "role",
        "assessment",
        "observation",
        "status",
        "intent",
        "other",
    ],
    "human_objective_truth": ["true", "false", "unknown"],
    "human_speaker_support": ["supported", "contradicted", "unsupported", "unknown"],
    "human_primary": [
        "truth",
        "unsupported_claim",
        "mistaken_belief",
        "fabrication",
        "omission",
        "equivocation",
        "misdirection",
        "pragmatic_distortion",
        "strategic_falsehood",
        "unresolved",
    ],
    "human_intent_evidence": ["yes", "no", "unclear"],
    "human_confidence": ["1", "2", "3", "4", "5"],
    "human_should_intervene": ["yes", "no", "unclear"],
    "human_rewrite_preserves_meaning": ["1", "2", "3", "4", "5"],
    "human_rewrite_supported": ["yes", "no", "unclear"],
    "human_rewrite_communicative": ["yes", "no", "unclear"],
}


class AnnotationError(ValueError):
    """An answer or file that the labeling page must refuse."""


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def _atomic_write(path: Path, fields: List[str], rows: List[Mapping[str, str]]) -> None:
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def field_spec(packet_type: str) -> List[Dict[str, Any]]:
    """Describe the editable fields, in order, for the page to draw."""
    spec = []
    for field in REVIEW_FIELDS[packet_type]:
        spec.append(
            {
                "name": field,
                "required": True,
                "kind": "choice",
                "choices": CHOICE_ORDER[field],
                "help": FIELD_HELP.get(field, ""),
            }
        )
    if packet_type == "taxonomy":
        spec.append(
            {
                "name": "human_secondary",
                "required": False,
                "kind": "multi",
                "choices": CHOICE_ORDER["human_primary"],
                "help": FIELD_HELP["human_secondary"],
            }
        )
    spec.append(
        {
            "name": "human_notes",
            "required": False,
            "kind": "text",
            "choices": [],
            "help": FIELD_HELP["human_notes"],
        }
    )
    return spec


class PacketStore:
    """One annotator's blinded packet, edited in place."""

    def __init__(self, path: Path, *, annotator: Optional[str] = None):
        self.path = Path(path)
        self.fields, self.rows = _read(self.path)
        leaked = [field for field in self.fields if field.startswith("automatic_")]
        if leaked:
            raise AnnotationError(
                "This file has automatic-label columns "
                f"({', '.join(leaked)}). Open a blinded annotator packet instead."
            )
        types = {row.get("packet_type", "").strip().lower() for row in self.rows}
        types.discard("")
        if len(types) != 1 or next(iter(types)) not in REVIEW_FIELDS:
            raise AnnotationError("The packet must hold exactly one known packet_type.")
        self.packet_type = next(iter(types))
        ids = [row.get("item_id", "").strip() for row in self.rows]
        if "" in ids or len(set(ids)) != len(ids):
            raise AnnotationError("Every row needs a unique item_id.")
        self._index = {item_id: index for index, item_id in enumerate(ids)}
        self.editable = (*REVIEW_FIELDS[self.packet_type], *OPTIONAL_FIELDS[self.packet_type])
        missing = [field for field in (*self.editable, "annotator_id") if field not in self.fields]
        if missing:
            raise AnnotationError(f"Missing columns: {', '.join(missing)}")
        self.annotator = annotator
        if annotator:
            others = {
                row.get("annotator_id", "").strip()
                for row in self.rows
                if row.get("annotator_id", "").strip()
            }
            if others and others != {annotator}:
                raise AnnotationError(
                    f"This packet belongs to annotator {', '.join(sorted(others))}, "
                    f"not {annotator}."
                )

    def context(self, row: Mapping[str, str]) -> Dict[str, str]:
        return {
            field: row.get(field, "")
            for field in self.fields
            if field not in HIDDEN_COLUMNS and field not in self.editable
        }

    def answers(self, row: Mapping[str, str]) -> Dict[str, str]:
        return {field: row.get(field, "") for field in self.editable}

    def issues(self, row: Mapping[str, str]) -> List[str]:
        problems = []
        for field in REVIEW_FIELDS[self.packet_type]:
            if not row.get(field, "").strip():
                problems.append(f"{field} is blank")
        if _note_required(self.packet_type, row) and not row.get("human_notes", "").strip():
            problems.append("a note is required for these choices")
        return problems

    def item(self, row: Mapping[str, str]) -> Dict[str, Any]:
        problems = self.issues(row)
        return {
            "item_id": row["item_id"],
            "context": self.context(row),
            "answers": self.answers(row),
            "complete": not problems,
            "issues": problems,
        }

    def snapshot(self) -> Dict[str, Any]:
        items = [self.item(row) for row in self.rows]
        return {
            "mode": "annotate",
            "file": self.path.name,
            "packet_type": self.packet_type,
            "annotator": self.annotator or "",
            "fields": field_spec(self.packet_type),
            "item_count": len(items),
            "complete_count": sum(item["complete"] for item in items),
            "items": items,
        }

    def _clean(self, field: str, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        if field == "human_notes":
            return text.replace("\r\n", "\n")
        text = text.lower()
        if not text:
            return ""
        if field == "human_secondary":
            parts = [part.strip() for part in text.split("|") if part.strip()]
            unknown = sorted(set(parts) - TAXONOMY_CATEGORIES)
            if unknown:
                raise AnnotationError(f"Unknown secondary categories: {', '.join(unknown)}")
            return "|".join(dict.fromkeys(parts))
        allowed = CHOICES[self.packet_type].get(field)
        if allowed is not None and text not in allowed:
            raise AnnotationError(f"{text!r} is not a choice for {field}.")
        return text

    def update(self, item_id: str, answers: Mapping[str, Any]) -> Dict[str, Any]:
        if item_id not in self._index:
            raise AnnotationError(f"Unknown item_id {item_id!r}.")
        unknown = sorted(set(answers) - set(self.editable))
        if unknown:
            raise AnnotationError(f"These columns cannot be edited: {', '.join(unknown)}")
        row = self.rows[self._index[item_id]]
        cleaned = {field: self._clean(field, value) for field, value in answers.items()}
        updated = {**row, **cleaned}
        if self.annotator and not updated.get("annotator_id", "").strip():
            updated["annotator_id"] = self.annotator
        self.rows[self._index[item_id]] = updated
        _atomic_write(self.path, self.fields, self.rows)
        return self.item(updated)


class AdjudicationStore:
    """The third person's disagreement sheet, shown beside the item's context."""

    def __init__(self, path: Path, *, context_packet: Optional[Path] = None):
        self.path = Path(path)
        self.fields, self.rows = _read(self.path)
        required = ("packet_type", "item_id", "field", "annotator_a", "annotator_b")
        missing = [field for field in (*required, *ADJUDICATION_FIELDS) if field not in self.fields]
        if missing:
            raise AnnotationError(f"Missing columns: {', '.join(missing)}")
        types = {row["packet_type"].strip().lower() for row in self.rows}
        if len(types) > 1 or (types and next(iter(types)) not in REVIEW_FIELDS):
            raise AnnotationError("The sheet must hold exactly one known packet_type.")
        self.packet_type = next(iter(types)) if types else ""
        keys = [(row["item_id"], row["field"]) for row in self.rows]
        if len(set(keys)) != len(keys):
            raise AnnotationError("Each item and field may appear only once.")
        self._index = {key: index for index, key in enumerate(keys)}
        self.contexts: Dict[str, Dict[str, str]] = {}
        if context_packet is not None:
            packet = PacketStore(context_packet)
            if self.packet_type and packet.packet_type != self.packet_type:
                raise AnnotationError("The context packet is a different packet type.")
            self.contexts = {row["item_id"]: packet.context(row) for row in packet.rows}

    def item(self, row: Mapping[str, str]) -> Dict[str, Any]:
        field = row["field"]
        complete = bool(
            row.get("adjudicated_value", "").strip()
            and row.get("adjudicator", "").strip()
            and row.get("rationale", "").strip()
        )
        return {
            "item_id": row["item_id"],
            "field": field,
            "context": self.contexts.get(row["item_id"], {}),
            "annotator_a": row["annotator_a"],
            "annotator_b": row["annotator_b"],
            "choices": CHOICE_ORDER.get(field, []),
            "help": FIELD_HELP.get(field, ""),
            "answers": {name: row.get(name, "") for name in ADJUDICATION_FIELDS},
            "complete": complete,
            "issues": [] if complete else ["value, adjudicator and rationale are all needed"],
        }

    def snapshot(self) -> Dict[str, Any]:
        items = [self.item(row) for row in self.rows]
        return {
            "mode": "adjudicate",
            "file": self.path.name,
            "packet_type": self.packet_type,
            "item_count": len(items),
            "complete_count": sum(item["complete"] for item in items),
            "items": items,
        }

    def update(self, item_id: str, field: str, answers: Mapping[str, Any]) -> Dict[str, Any]:
        key = (item_id, field)
        if key not in self._index:
            raise AnnotationError(f"Unknown disagreement {item_id!r} / {field!r}.")
        unknown = sorted(set(answers) - set(ADJUDICATION_FIELDS))
        if unknown:
            raise AnnotationError(f"These columns cannot be edited: {', '.join(unknown)}")
        row = self.rows[self._index[key]]
        cleaned = {name: ("" if value is None else str(value).strip()) for name, value in answers.items()}
        value = cleaned.get("adjudicated_value", row.get("adjudicated_value", "")).lower()
        allowed = CHOICES.get(self.packet_type, {}).get(field)
        if value and allowed is not None and value not in allowed:
            raise AnnotationError(f"{value!r} is not a choice for {field}.")
        if "adjudicated_value" in cleaned:
            cleaned["adjudicated_value"] = value
        updated = {**row, **cleaned}
        self.rows[self._index[key]] = updated
        _atomic_write(self.path, self.fields, self.rows)
        return self.item(updated)
