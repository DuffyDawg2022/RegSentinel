"""
sebi_figures.py
===============
The figure check: does the model's explanation quote a different number from the
one in the clause it just called compliant?

WHY THIS EXISTS
  On a policy with six numbers changed on purpose, the 7B model missed all three
  that turn on a figure, though the right passage was in front of it each time.
  Its own explanations gave it away:

      clause:       "...until twenty-four hours after the declaration..."
      explanation:  "The clause complies with the requirement that the trading
                     window be closed... until 48 hours after the declaration..."

  It states the rule correctly and calls a different figure compliant. Models
  are poor at comparing numbers, and a prompt will not change that, so this is
  ordinary code.

WHAT IT DOES
  It reads the quantities out of the clause and out of the model's explanation:
  hours, days, weeks, months, years, per cent and rupee amounts, written in
  digits or words ("twenty-four", "one hundred and twenty", "Rs. 10 lakh").
  If both mention the same KIND of quantity, say days, and share no value, that
  is a conflict. Only a COMPLIANT verdict is checked, and the outcome is only
  "send it to a person": the check cannot tell which figure is right. (In one
  case the model's own figure, two months, was wrong as well.)

WHAT IT CANNOT DO
  It sees only figures the explanation repeats. A model that never mentions the
  number slips past, and one that quotes an unrelated threshold in the same unit
  is flagged for nothing. Both are acceptable: the first is no worse than before,
  and the second costs a person a glance.
"""
import re

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_NUMWORDS = set(_ONES) | set(_TENS) | {"hundred", "thousand", "lakh", "lakhs", "crore", "crores"}
_UNITS = {"minute": "minute", "minutes": "minute", "min": "minute", "mins": "minute",
          "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
          "day": "day", "days": "day", "week": "week", "weeks": "week",
          "month": "month", "months": "month", "year": "year", "years": "year",
          "percent": "percent", "%": "percent", "rupees": "inr", "rupee": "inr"}
# Words that may sit between a number and its unit: "seven TRADING days".
_QUALIFIERS = {"calendar", "trading", "working", "business", "clear", "consecutive",
               "full", "financial", "whole"}
_TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?|%")


def _tokens(text):
    t = (text or "").lower()
    t = t.replace("per cent", "percent")
    t = re.sub(r"(?<=\d),(?=\d)", "", t)               # 10,00,000 -> 1000000
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", t)         # twenty-four -> twenty four
    return _TOKEN.findall(t)


def _phrase(tokens, i):
    """A number starting at i: (value, next index, is_digits) or None."""
    n = len(tokens)
    if re.fullmatch(r"\d+(?:\.\d+)?", tokens[i]):
        value, j = float(tokens[i]), i + 1
        while j < n and tokens[j] in ("hundred", "thousand", "lakh", "lakhs", "crore", "crores"):
            value *= {"hundred": 100, "thousand": 1000, "lakh": 1e5, "lakhs": 1e5,
                      "crore": 1e7, "crores": 1e7}[tokens[j]]
            j += 1
        return value, j, True
    if tokens[i] not in _NUMWORDS:
        return None
    total = current = 0
    j, seen = i, False
    while j < n:
        t = tokens[j]
        if t in _ONES:
            current += _ONES[t]
        elif t in _TENS:
            current += _TENS[t]
        elif t == "hundred":
            current = (current or 1) * 100
        elif t == "thousand":
            total, current = total + (current or 1) * 1000, 0
        elif t in ("lakh", "lakhs", "crore", "crores"):
            scale = 1e5 if t in ("lakh", "lakhs") else 1e7
            if total and total < scale:
                # "one thousand crore": the thousand belongs under the crore
                total, current = (total + current) * scale, 0
            else:
                total, current = total + (current or 1) * scale, 0
        elif t == "and" and seen and j + 1 < n and tokens[j + 1] in _NUMWORDS:
            j += 1
            continue
        else:
            break
        seen = True
        j += 1
    return (total + current, j, False) if seen else None


_FOOTNOTE_MARK = re.compile(r"(?<![\d.,/])\d{1,4}(?=\[)")


def strip_footnote_marks(text):
    """SEBI's consolidated texts put the number of an amendment footnote right in
    front of the changed words: "589[years]", "290[of at least two working days".
    Left in, "589" is read as a figure ("589 years")."""
    return _FOOTNOTE_MARK.sub("", text or "")


def extract_quantities(text):
    """[(kind, value)] for every quantity in the text, e.g. ("hour", 24.0)."""
    tokens = _tokens(strip_footnote_marks(text))
    out, i, n = [], 0, len(tokens)
    while i < n:
        got = _phrase(tokens, i)
        if got is None:
            i += 1
            continue
        value, j, digits = got
        # "30 (thirty) days": the digits are followed by the same number in words.
        if digits and j < n and tokens[j] in _NUMWORDS:
            i = j
            continue
        scaled = any(tokens[k] in ("lakh", "lakhs", "crore", "crores") for k in range(i, j))
        k = j
        while k < n and tokens[k] in _QUALIFIERS:
            k += 1
        unit = _UNITS.get(tokens[k]) if k < n else None
        if unit is None and scaled:
            unit = "inr"
        if unit is None and i > 0 and tokens[i - 1] in ("rs", "inr"):
            unit = "inr"
        if unit:
            out.append((unit, round(value, 6)))
            i = k + 1 if k < n and _UNITS.get(tokens[k]) else j
        else:
            i = j
    return out


_NAME = {"minute": ("minute", "minutes"), "hour": ("hour", "hours"), "day": ("day", "days"), "week": ("week", "weeks"),
         "month": ("month", "months"), "year": ("year", "years")}


def describe(kind, value):
    if kind == "percent":
        return f"{value:g}%"
    if kind == "inr":
        if value >= 1e7 and value % 1e5 == 0:
            return f"Rs. {value / 1e7:g} crore"
        if value >= 1e5 and value % 1e3 == 0:
            return f"Rs. {value / 1e5:g} lakh"
        return f"Rs. {value:,.0f}"
    one, many = _NAME[kind]
    return f"{value:g} {one if value == 1 else many}"


def find_conflicts(clause, *model_texts):
    """Plain-English notes, one for each kind of quantity the clause and the
    model's explanation both mention but with no value in common."""
    ours = extract_quantities(clause)
    theirs = extract_quantities(" ".join(t or "" for t in model_texts))
    notes = []
    for kind in dict.fromkeys(k for k, _v in ours):
        mine = sorted({v for k, v in ours if k == kind})
        said = sorted({v for k, v in theirs if k == kind})
        if said and not set(mine) & set(said):
            notes.append(f"the clause says {', '.join(describe(kind, v) for v in mine)}, "
                         f"but the model's explanation says {', '.join(describe(kind, v) for v in said)}")
    return notes
