"""SR 11-7 automated governance gate evaluator producing GREEN/AMBER/RED approval decisions."""

from __future__ import annotations

from typing import Any

from modelguard.config import GateRule, GovernancePolicy


def _evaluate_rule(value: float, rule: GateRule) -> tuple[str, str]:
    if rule.direction == "higher_is_better":
        g_min = rule.green_min if rule.green_min is not None else 0.0
        a_min = rule.amber_min if rule.amber_min is not None else g_min
        if value >= g_min:
            return "GREEN", f">= {g_min:.3f}"
        if value >= a_min:
            return "AMBER", f"[{a_min:.3f}, {g_min:.3f})"
        return "RED", f"< {a_min:.3f}"

    g_max = rule.green_max if rule.green_max is not None else 1.0
    a_max = rule.amber_max if rule.amber_max is not None else g_max
    if value <= g_max:
        return "GREEN", f"<= {g_max:.3f}"
    if value <= a_max:
        return "AMBER", f"({g_max:.3f}, {a_max:.3f}]"
    return "RED", f"> {a_max:.3f}"


def evaluate_governance_gates(
    metrics: dict[str, float],
    policy: GovernancePolicy,
) -> dict[str, Any]:
    """Evaluate observed validation & drift metrics against explicit YAML SR 11-7 policy rules."""
    gate_results: list[dict[str, Any]] = []
    counts = {"GREEN": 0, "AMBER": 0, "RED": 0}

    for gate_id, rule in policy.gates.items():
        observed = float(metrics.get(gate_id, 0.0))
        status, threshold_text = _evaluate_rule(observed, rule)
        counts[status] += 1
        gate_results.append(
            {
                "gate_id": gate_id,
                "description": rule.description,
                "direction": rule.direction,
                "observed": round(observed, 4),
                "threshold_target": (
                    f">= {rule.green_min:.3f}"
                    if rule.direction == "higher_is_better" and rule.green_min is not None
                    else f"<= {rule.green_max:.3f}"
                ),
                "triggered_band": threshold_text,
                "status": status,
                "remediation": rule.remediation if status != "GREEN" else "Control satisfied.",
            }
        )

    if counts["RED"] > 0:
        overall_rating = "RED"
        decision = "REJECTED_REMEDIATION_REQUIRED"
        summary = f"{counts['RED']} critical control(s) breached RED threshold; remediation required before deployment."
    elif counts["AMBER"] > 0:
        overall_rating = "AMBER"
        decision = "APPROVED_WITH_CONDITIONS"
        summary = f"{counts['AMBER']} control(s) in AMBER advisory zone; approved with enhanced monitoring & abstention controls."
    else:
        overall_rating = "GREEN"
        decision = "APPROVED_FOR_PRODUCTION"
        summary = "All SR 11-7 validation, calibration, robustness, and drift gates satisfied."

    return {
        "policy_version": policy.policy_version,
        "framework": policy.framework,
        "overall_rating": overall_rating,
        "decision": decision,
        "summary": summary,
        "counts": counts,
        "gates": gate_results,
    }
