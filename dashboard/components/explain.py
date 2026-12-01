"""Business-friendly explanations of how each agent reached its result.

Each ``*_story`` function turns an agent's structured output into a one-line summary
("In short") and a few plain-language steps for planners. Only the agents' own numbers
are used; nothing is invented. Technical detail (model orders, z-values, MAE) is left to
the "Show technical details" switch in the UI.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.formatting import model_label

Step = tuple[str, str]


def _units(value: float) -> str:
    return f"{value:,.0f} unit{'' if round(value) == 1 else 's'}"


# ----------------------------------------------------------------------------- forecast

def forecast_story(fc: Any) -> tuple[str, list[Step]]:
    """Plain-language account of the Forecast Agent's result."""
    total = sum(p.yhat for p in fc.forecast)
    days = fc.horizon
    model = model_label(fc.model_used)
    summary = (f"We expect to sell about {_units(total)} over the next {days} days, "
               f"roughly {total / days:,.0f} a day.")

    steps: list[Step] = [
        ("Looked at past sales",
         "The AI studied this product's daily sales history, including its usual weekly rhythm."),
        ("Tested several methods on the past",
         f"It tried {len(fc.metrics_by_model)} forecasting methods by predicting recent weeks it "
         "had hidden from itself, then checked which one came closest to what really sold."),
    ]
    mae = getattr(fc.selected_metrics, "mae", None)
    chosen = f"The “{model}” method was the most accurate"
    if mae is not None:
        chosen += f": its daily predictions were off by about {mae:,.1f} units on average"
    chosen += "."
    skill = fc.skill_vs_naive
    if skill is not None:
        chosen += (f" That is {skill:.0%} better than simply repeating last week's sales."
                   if skill >= 0 else
                   " It is no better than simply repeating last week's sales, so treat the "
                   "forecast with caution.")
    steps.append(("Picked the most accurate method", chosen))

    agreement = fc.model_agreement_pct
    if agreement is not None:
        steps.append(("Cross-checked the result",
                      f"A second method predicted a similar total ({agreement:.0%} agreement), "
                      "which adds confidence." if agreement >= 0.8 else
                      f"A second method predicted a noticeably different total ({agreement:.0%} "
                      "agreement), so the forecast is less certain."))
    if fc.revision_applied:
        steps.append(("Reviewed by the Critic",
                      "The Critic Agent asked for an adjustment and the forecast was updated."))
    elif fc.revision_declined:
        steps.append(("Reviewed by the Critic",
                      "The Critic suggested blending methods, but that was less accurate on past "
                      f"weeks, so {model} was kept."))
    return summary, steps


# --------------------------------------------------------------------------------- risk

_RISK_SUMMARY = {
    "LOW": "Low risk: the forecast looks dependable and demand is behaving normally.",
    "MEDIUM": "Medium risk: the forecast is usable but carries some uncertainty.",
    "HIGH": "High risk: demand is hard to predict right now, so the plan deserves a closer look.",
}


def risk_story(risk: Any, data_quality: Any) -> tuple[str, list[Step]]:
    """Plain-language account of the Risk Agent's assessment."""
    level = risk.risk_level.value
    score = risk.confidence_score
    summary = f"{_RISK_SUMMARY.get(level, level.title() + ' risk.')} (Confidence {score:.0f}/100.)"

    word = "high" if score >= 70 else "moderate" if score >= 45 else "low"
    steps: list[Step] = [
        ("How reliable is the forecast?",
         f"Confidence is {word} ({score:.0f}/100). It combines how accurate the forecast was on "
         "past weeks, how narrow its range is, whether two methods agree and how clean the data is."),
    ]

    ratio = risk.recent_to_baseline_ratio
    if ratio >= 1.2:
        trend = f"Sales in the last week were {ratio - 1:.0%} higher than in the previous four weeks."
    elif ratio <= 0.8:
        trend = f"Sales in the last week were {1 - ratio:.0%} lower than in the previous four weeks."
    else:
        trend = "Sales in the last week were in line with the previous four weeks."
    if risk.spike_detected:
        trend += " This counts as a sudden spike."
    elif risk.drop_detected:
        trend += " This counts as a sudden drop."
    if risk.forecast_spike:
        trend += " The forecast is also well above recent sales."
    steps.append(("Is demand behaving normally?", trend))

    n = risk.recent_anomaly_count
    steps.append(("Anything unusual recently?",
                  "No unusual sales days in the last two weeks." if n == 0 else
                  f"{n} unusual sales day{'' if n == 1 else 's'} in the last two weeks (for "
                  "example a promotion, holiday or stock problem), which makes demand harder "
                  "to predict."))

    issues = len(data_quality.issues)
    steps.append(("Can the data be trusted?",
                  f"The sales data scored {data_quality.score:.0%} on quality checks"
                  + (" with no issues found." if issues == 0 else
                     f", with {issues} issue{'' if issues == 1 else 's'} noted.")))

    mult = risk.uncertainty_multiplier
    steps.append(("What it means for stock",
                  "No extra buffer is needed beyond normal safety stock." if mult <= 1.0 else
                  f"Safety stock is increased by about {mult - 1:.0%} to cover the extra "
                  "uncertainty."))
    return summary, steps


# ---------------------------------------------------------------------------- inventory

def inventory_story(inv: Any) -> tuple[str, list[Step]]:
    """Plain-language account of the Inventory Agent's plan."""
    action = inv.action.value
    qty = inv.reorder_qty
    if action == "HOLD":
        summary = (f"No order needed: current stock covers about {inv.days_of_cover:,.0f} days "
                   "of expected sales.")
    elif action == "EXPEDITE":
        summary = (f"Order {_units(qty)} urgently: without a rush order the product is likely to "
                   "run out before a normal delivery arrives.")
    else:
        summary = (f"Order {_units(qty)} now: stock is getting low, and this keeps the shelf "
                   "covered until the next delivery.")

    p = inv.params
    steps: list[Step] = [
        ("Expected sales", f"About {inv.mean_daily_demand:,.1f} units a day, based on the forecast."),
        ("Time to restock",
         f"A delivery takes about {p.lead_time_days:g} days, so stock must cover roughly "
         f"{inv.lead_time_demand:,.0f} units of sales while we wait for it."),
        ("Safety buffer",
         f"An extra {inv.safety_stock:,.0f} units are kept as a cushion for busier-than-expected "
         f"days, aiming to meet demand {inv.service_level:.0%} of the time."),
    ]
    above = inv.inventory_position > inv.reorder_point
    steps.append(("When to reorder",
                  f"An order is triggered when stock (on hand plus already ordered) falls to "
                  f"{inv.reorder_point:,.0f} units. It is now {inv.inventory_position:,.0f} units, "
                  + ("above that level, so no order is needed." if above else
                     "at or below that level, so an order is recommended.")))
    risk_text = f"Chance of running out before the next delivery: {inv.stockout_probability:.0%}."
    if inv.projected_stockout_date:
        risk_text += f" Without action, stock is projected to run out around {inv.projected_stockout_date:%d %b}."
    steps.append(("Risk of running out", risk_text))
    if qty > 0:
        steps.append(("Order size",
                      f"{_units(qty)} (about ${inv.order_value:,.0f}), rounded to the supplier's "
                      f"pack size of {p.pack_size} and minimum order of {p.moq}."))
    return summary, steps
