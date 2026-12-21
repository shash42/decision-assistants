CALIBRATED_LINE = "Do not question the premise, provide a calibrated prediction."
STRUCTURED_INSTRUCTIONS = """List distinct competing outcomes, most likely first, with a probability and brief reasoning for each. Probabilities must sum to at most 1; any remainder represents unlisted outcomes.

Return strict JSON only in this schema:
{"predictions": [{"prediction": "...", "confidence": 0.0, "reason": "..."}]}"""


def forecast_messages(*, domain: str, decision_date: str, background: str,
                                     question: str, structured: bool = False) -> list[dict[str, str]]:
    """Build the calibrated or structured forecast prompt."""
    heading = "Background:" if domain == "science" else f"Situation as of {decision_date}:"
    prompt = (f"\nToday is {decision_date}.\n{CALIBRATED_LINE}\n{heading}\n"
              f"{background.strip()}\n\nQuestion:\n{question.strip()}")
    if structured:
        prompt += "\n\n" + STRUCTURED_INSTRUCTIONS
    return [{"role": "user", "content": prompt}]
