"""
cost_estimator.py – Rule-based repair cost estimation.

Takes detected damages + car type → returns itemized costs and a pre-approved amount.
"""

from dataclasses import dataclass
from typing import List
from config import (
    BASE_REPAIR_COST,
    CAR_TYPE_MULTIPLIER,
    SEVERITY_LEVELS,
    PRE_APPROVED_PERCENTAGE,
)


@dataclass
class CostLineItem:
    part: str
    severity: str
    base_cost: float
    adjusted_cost: float


@dataclass
class CostEstimate:
    line_items: List[CostLineItem]
    subtotal: float
    tax: float
    total: float
    pre_approved: float
    car_type: str


def estimate_cost(detections, car_type: str = "Sedan") -> CostEstimate:
    """
    Compute itemized repair cost for each detected damage.

    Parameters
    ----------
    detections : list[Detection]
        Output from damage_detector.detect_damage().
    car_type : str
        One of the keys in CAR_TYPE_MULTIPLIER.

    Returns
    -------
    CostEstimate
    """
    car_mult = CAR_TYPE_MULTIPLIER.get(car_type, 1.0)
    line_items: List[CostLineItem] = []

    for det in detections:
        base = BASE_REPAIR_COST.get(det.part_name, 300)
        sev_mult = SEVERITY_LEVELS.get(det.severity, {}).get("multiplier", 1.0)
        adjusted = round(base * sev_mult * car_mult, 2)

        line_items.append(CostLineItem(
            part=det.part_name,
            severity=det.severity,
            base_cost=base,
            adjusted_cost=adjusted,
        ))

    subtotal = sum(item.adjusted_cost for item in line_items)
    tax = round(subtotal * 0.18, 2)          # 18 % GST
    total = round(subtotal + tax, 2)
    pre_approved = round(total * PRE_APPROVED_PERCENTAGE, 2)

    return CostEstimate(
        line_items=line_items,
        subtotal=round(subtotal, 2),
        tax=tax,
        total=total,
        pre_approved=pre_approved,
        car_type=car_type,
    )
