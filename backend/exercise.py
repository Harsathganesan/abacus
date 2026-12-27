"""Exercise parsing and column-wise feedback."""
import re

import config


def evaluate(text):
    """Answer of a sum such as '23 + 14 - 5', without using eval()."""
    compact = text.replace(" ", "")
    if len(compact) > 40 or not re.fullmatch(r"\d{1,3}([+-]\d{1,3})+", compact):
        raise ValueError("Write the exercise like 23 + 14 or 120 - 45 + 8")
    total = 0
    for term in re.findall(r"[+-]?\d+", compact):
        total += int(term)
    if not 0 <= total <= 999:
        raise ValueError("The answer must be from 0 to 999")
    return total


def digits(value):
    return [int(c) for c in "%03d" % value]


def feedback(expected, shown):
    """One entry per place-value column."""
    out = []
    for place, want, got in zip(config.PLACES, digits(expected), shown):
        correct = want == got
        message = ("The %s column is correct." if correct
                   else "Please check the %s column.") % place
        out.append({"place": place, "shown": got, "correct": correct, "message": message})
    return out
