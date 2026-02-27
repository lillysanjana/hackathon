"""
fraud_checker.py – Image fraud detection module.

Three fraud signals:
  1. Perceptual hash lookup  – catch reused/duplicate images.
  2. EXIF metadata analysis  – flag editing-software fingerprints.
  3. Overall risk score       – Low / Medium / High.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from PIL import Image
from PIL.ExifTags import TAGS
import imagehash
from config import HASH_DB_FILE, EDITING_SOFTWARE_KEYWORDS


@dataclass
class FraudResult:
    risk_level: str                         # Low / Medium / High
    risk_score: int                         # 0-100
    is_duplicate: bool
    duplicate_claim_id: Optional[str]
    editing_detected: bool
    editor_name: Optional[str]
    metadata: Dict[str, str]
    flags: List[str] = field(default_factory=list)


def check_fraud(pil_image: Image.Image, claim_id: str = "NEW") -> FraudResult:
    """
    Run all fraud checks on a PIL image.

    Parameters
    ----------
    pil_image : PIL.Image.Image
    claim_id  : str – identifier for the current claim.

    Returns
    -------
    FraudResult
    """
    flags: List[str] = []
    risk_score = 0

    # ── 1. Duplicate image check ──────────────────
    is_dup, dup_id = _check_duplicate(pil_image, claim_id)
    if is_dup:
        flags.append(f"[WARNING] Image matches a previous claim ({dup_id})")
        risk_score += 50

    # ── 2. EXIF / metadata analysis ───────────────
    metadata = _extract_metadata(pil_image)
    editing_detected, editor_name = _check_editing(metadata)
    if editing_detected:
        flags.append(f"[WARNING] Editing software detected: {editor_name}")
        risk_score += 30

    # ── 3. Basic consistency checks ───────────────
    # Very small or very large files can be suspicious
    w, h = pil_image.size
    if w < 200 or h < 200:
        flags.append("[WARNING] Image resolution suspiciously low")
        risk_score += 10
    if w > 8000 or h > 8000:
        flags.append("[WARNING] Image resolution unusually high - possible composite")
        risk_score += 5

    # No EXIF at all can indicate a screenshot / fabrication
    if not metadata:
        flags.append("[INFO] No EXIF metadata found (could be a screenshot)")
        risk_score += 10

    if not flags:
        flags.append("[OK] No fraud indicators found")

    # ── Risk level ────────────────────────────────
    risk_score = min(risk_score, 100)
    if risk_score >= 50:
        risk_level = "High"
    elif risk_score >= 25:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return FraudResult(
        risk_level=risk_level,
        risk_score=risk_score,
        is_duplicate=is_dup,
        duplicate_claim_id=dup_id if is_dup else None,
        editing_detected=editing_detected,
        editor_name=editor_name,
        metadata=metadata,
        flags=flags,
    )


# ──────────────────────────────────────────────
#  Internal helpers
# ──────────────────────────────────────────────
def _check_duplicate(pil_image: Image.Image, claim_id: str) -> tuple:
    """Compute perceptual hash and compare against stored hashes."""
    p_hash = str(imagehash.phash(pil_image))
    a_hash = str(imagehash.average_hash(pil_image))
    current_key = f"{p_hash}_{a_hash}"

    db = _load_hash_db()
    for stored_claim, stored_key in db.items():
        if stored_claim == claim_id:
            continue
        if stored_key == current_key:
            return True, stored_claim

    # Store current hash
    db[claim_id] = current_key
    _save_hash_db(db)
    return False, None


def _load_hash_db() -> dict:
    if os.path.exists(HASH_DB_FILE):
        with open(HASH_DB_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_hash_db(db: dict) -> None:
    with open(HASH_DB_FILE, "w") as f:
        json.dump(db, f, indent=2)


def _extract_metadata(pil_image: Image.Image) -> Dict[str, str]:
    """Pull EXIF tags into a readable dict."""
    meta: Dict[str, str] = {}
    try:
        exif_data = pil_image._getexif()
        if exif_data:
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                meta[str(tag)] = str(value)[:120]  # truncate long values
    except Exception:
        pass
    # Also check the info dict (PNG, WebP, etc.)
    for k, v in pil_image.info.items():
        if isinstance(k, str) and isinstance(v, str):
            meta[k] = v[:120]
    return meta


def _check_editing(metadata: Dict[str, str]) -> tuple:
    """Check metadata fields for known editing software signatures."""
    fields_to_check = ["Software", "Creator", "ProcessingSoftware",
                       "HistorySoftwareAgent", "CreatorTool"]
    for field_name in fields_to_check:
        value = metadata.get(field_name, "").lower()
        for kw in EDITING_SOFTWARE_KEYWORDS:
            if kw in value:
                return True, metadata.get(field_name, kw.title())

    # Check all values as a fallback
    for v in metadata.values():
        v_lower = v.lower()
        for kw in EDITING_SOFTWARE_KEYWORDS:
            if kw in v_lower:
                return True, kw.title()

    return False, None
