"""Single-image evidence schema. Boxes describe source regions, never 3D contact."""
from __future__ import annotations

import json
import math

SCHEMA_VERSION = 1


def interaction_prompt(subject: str, obj: str) -> str:
    return f'''Describe only the interaction visible in this ONE image.
The expected instances are A: {subject}; B: {obj}. These are identity hints, not evidence.
Do not infer a desired action from the hints. Describe observed pose, object state,
occlusion and visible support/grasp. If hidden or ambiguous, say uncertain instead of inventing contact.
Return only JSON with this schema:
{{"scene_caption":"one factual sentence, max 45 words",
"interaction_caption":"visible relative pose, grasp/support and object state, max 70 words",
"interaction_status":"visible or uncertain or absent",
"regions":[{{"bbox":[xmin,ymin,xmax,ymax],"description":"visible local evidence, max 25 words","status":"visible or uncertain"}}],
"issues":["short visible defect, if any"]}}
All boxes are normalized 0..1000 in THIS image, enclosing both sides of the local interaction
and enough surrounding context. Give 1 to 3 regions if visible, zero if absent.
Use no keypoints, no depth, no claims of measured penetration or physical correctness.
Include both instances in the scene caption. Describe folded/open or held/resting object states when visible.'''


def validate_annotation(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Annotation must be a JSON object")
    for field in ("scene_caption", "interaction_caption"):
        if not isinstance(value.get(field), str) or not value[field].strip() or len(value[field]) > 1800:
            raise ValueError(f"Invalid {field}")
    if value.get("interaction_status") not in {"visible", "uncertain", "absent"}:
        raise ValueError("Invalid interaction_status")
    regions = value.get("regions")
    if not isinstance(regions, list) or len(regions) > 3:
        raise ValueError("Expected at most three source regions")
    if value["interaction_status"] == "visible" and not regions:
        raise ValueError("Visible interaction needs a source region")
    for region in regions:
        box = region.get("bbox")
        if (not isinstance(box, list) or len(box) != 4 or
                any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1000 for x in box) or
                not (box[0] < box[2] and box[1] < box[3])):
            raise ValueError("Invalid source box")
        if region.get("status") not in {"visible", "uncertain"}:
            raise ValueError("Invalid region status")
        if not isinstance(region.get("description"), str) or not region["description"].strip():
            raise ValueError("Region description required")
    if not isinstance(value.get("issues"), list) or any(not isinstance(x, str) for x in value["issues"]):
        raise ValueError("issues must be a string list")
    return value


def parse_annotation(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    return validate_annotation(json.loads(raw))
