"""Check that the numbers, dates and names in a claim appear in the quotes that support it.

This catches invented specifics. It cannot tell whether a quote supports the claim's meaning.
"""
from __future__ import annotations

import re

_MONTHS = {name: i for i, names in enumerate((
    ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",), ("jun", "june"),
    ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"), ("oct", "october"),
    ("nov", "november"), ("dec", "december")), start=1) for name in names}
_WORDS = {word: i for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
# Capitalised for grammar, not because they name something.
_COMMON = set("""a an the i it its this that these those he she they we you his her their our your there here
yes no not none nobody someone everyone and or but if so also both all each every any some most several many
as at by for from in of on to with within after before during since until while when where which who what
according additionally however currently therefore meanwhile based because although overall only is are was were
has have had do does did can could will would should may might must there's it's""".split())
_NAMING_VERB = r"(?:leads|owns|manages|reported|said|wrote|approved|handles|is\s+(?:leading|responsible|assigned|managing))"
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))


def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    found = {str(int(n)) for n in re.findall(r"\d+", text)}
    found |= {str(_WORDS[w]) for w in re.findall(r"[a-z]+", text) if w in _WORDS}
    # "May" and "march" are also ordinary words, so months only count beside a number or after "in/by".
    for before, month, after in re.findall(
            rf"(\d(?:st|nd|rd|th)?\s+(?:of\s+)?|\b(?:in|by|until|since|before|after)\s+)?\b({_MONTH_NAMES})\b\.?(\s+\d)?", text):
        if before or after:
            found.add(str(_MONTHS[month]))
    return found


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]+", text.lower())
    return set(words) | {w[:-1] for w in words if w.endswith("s")}


def _names(claim: str, context: str) -> set[str]:
    names = set()
    lowercase_words = set(re.findall(r"\b[a-z][^\W\d_]*", context))
    context_words = _tokens(context)
    for match in re.finditer(r"[^\W\d_]+(?:[’'][^\W\d_]+)?", claim):
        word = re.sub(r"[’']s$", "", match.group())
        lower = word.lower()
        if not word[0].isupper() or lower in _COMMON or lower in _MONTHS or lower in _WORDS or len(word) < 2:
            continue
        starts_sentence = re.search(r"(?:^|[.!?:;\n•\-–—(\"“])\s*$", claim[:match.start()])
        if starts_sentence and not word.isupper():
            # Any word is capitalised here. Treat it as a name if the documents always do, or by its verb.
            always_capital = lower in context_words and lower not in lowercase_words
            if not always_capital and not re.match(rf"\s+{_NAMING_VERB}\b", claim[match.end():]):
                continue
            if lower in lowercase_words:
                continue
        names.add(lower)
    return names


def unsupported_details(claim: str, citations: list[dict], context: str) -> list[str]:
    """Return the numbers and names in `claim` that no supporting quote (or its filename) contains."""
    quotes = " \n".join(c["evidence"] for c in citations)
    sources = " ".join(c["source"] for c in citations)
    # A count such as "two tasks" is fine when that many quotes back it.
    numbers = _numbers(claim) - _numbers(quotes) - _numbers(sources) - {str(len(citations))}
    known = _tokens(quotes) | _tokens(sources)
    names = {n for n in _names(claim, context) if n not in known and n.rstrip("s") not in known}
    return sorted(numbers) + sorted(names)
