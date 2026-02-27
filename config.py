"""
config.py – Central configuration for the Instant Motor Claim Estimator.
Contains repair cost tables, severity thresholds, and UI constants.
"""

# ──────────────────────────────────────────────
#  Car Types
# ──────────────────────────────────────────────
CAR_TYPES = ["Sedan", "SUV", "Hatchback", "Luxury", "Truck"]

# ──────────────────────────────────────────────
#  Damage Parts that can be detected
# ──────────────────────────────────────────────
DAMAGE_PARTS = [
    "Bumper",
    "Door",
    "Headlight",
    "Windshield",
    "Hood",
    "Fender",
    "Trunk",
    "Side Mirror",
    "Tail Light",
]

# ──────────────────────────────────────────────
#  Severity Levels
# ──────────────────────────────────────────────
SEVERITY_LEVELS = {
    "Minor":    {"color": "#22C55E", "emoji": "🟢", "multiplier": 1.0},
    "Moderate": {"color": "#F59E0B", "emoji": "🟡", "multiplier": 1.8},
    "Severe":   {"color": "#EF4444", "emoji": "🔴", "multiplier": 3.0},
}

# ──────────────────────────────────────────────
#  Base Repair Cost (USD) per Part
#  These are multiplied by severity & car-type factors.
# ──────────────────────────────────────────────
BASE_REPAIR_COST = {
    "Bumper":      350,
    "Door":        500,
    "Headlight":   250,
    "Windshield":  400,
    "Hood":        600,
    "Fender":      450,
    "Trunk":       550,
    "Side Mirror": 150,
    "Tail Light":  200,
}

# Car-type cost multiplier
CAR_TYPE_MULTIPLIER = {
    "Sedan":     1.0,
    "SUV":       1.25,
    "Hatchback": 0.9,
    "Luxury":    2.0,
    "Truck":     1.3,
}

# Pre-approved claim percentage (shown to the user)
PRE_APPROVED_PERCENTAGE = 0.85

# ──────────────────────────────────────────────
#  Detection Thresholds (OpenCV-based heuristic)
# ──────────────────────────────────────────────
# Minimum contour area (% of image) to count as damage
MIN_DAMAGE_AREA_PCT = 0.5
# Severity boundaries (% of bounding-box filled by anomaly)
SEVERITY_THRESHOLDS = {
    "Minor":    (0, 20),
    "Moderate": (20, 50),
    "Severe":   (50, 100),
}

# ──────────────────────────────────────────────
#  Fraud Detection
# ──────────────────────────────────────────────
HASH_DB_FILE = "hashes.json"
EDITING_SOFTWARE_KEYWORDS = [
    "photoshop", "gimp", "lightroom", "affinity",
    "snapseed", "pixlr", "canva", "paint.net",
]

# ──────────────────────────────────────────────
#  UI Colours & Styling
# ──────────────────────────────────────────────
BRAND_GRADIENT = "linear-gradient(135deg, #FF6B35 0%, #F7C948 100%)"
CARD_BG = "rgba(26, 31, 46, 0.85)"
GLASS_BORDER = "1px solid rgba(255,255,255,0.08)"
