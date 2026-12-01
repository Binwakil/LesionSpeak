"""Rule-based reading of a generated finding into structured fields for display.

A keyword heuristic for the frontend only: it is not part of the study's evaluation and has not
been validated against radiologist annotations.
"""
from __future__ import annotations

import re

_LOBES = r"(frontal|parietal|temporal|occipital|insular?|cerebell\w*|brainstem|thalam\w*|basal ganglia|corpus callosum|ventric\w*)"
_NEG = r"\b(no|not|without|absent|absence of|negative for)\b[^.;,]{0,30}"
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*[x\*×]\s*(\d+(?:\.\d+)?)(?:\s*[x\*×]\s*(\d+(?:\.\d+)?))?\s*(mm|cm)", re.I)
_SIGNAL = re.compile(r"\b((?:mixed |slightly |markedly )?(?:high|low|iso|hyper|hypo)[- ]?(?:intense|intensity|signal)(?: intensit(?:y|ies))?|isointense|hyperintense|hypointense)\b", re.I)


def _state(text: str, term: str) -> str | None:
    match = re.search(term, text, re.I)
    if not match:
        return None
    before = text[max(0, match.start() - 40):match.start()]
    return "absent" if re.search(_NEG + r"$", before, re.I) else "present"


def extract_findings(text: str) -> dict:
    t = text or ""
    lower = t.lower()
    sides = sorted(set(re.findall(r"\b(left|right|bilateral)\b", re.sub(r"(shift|deviat\w*|displac\w*)[^.;]{0,30}(to the )?(left|right)", " ", lower))))
    size = _SIZE.search(t)
    dims = None
    if size:
        factor = 10.0 if size.group(4).lower() == "cm" else 1.0
        dims = [float(g) * factor for g in size.groups()[:3] if g]
    enhancement = _state(t, r"\benhanc\w*")
    pattern = "ring" if re.search(r"ring[- ]?(like|shaped)?", lower) else ("nodular" if "nodular" in lower else None)
    return {
        "side": sides,
        "location": sorted(set(m.group(1) for m in re.finditer(_LOBES, lower))),
        "size_mm": dims,
        "signal": sorted(set(m.group(1).lower() for m in _SIGNAL.finditer(t))),
        "enhancement": enhancement and (f"{enhancement}{', ' + pattern if pattern and enhancement == 'present' else ''}"),
        "edema": _state(t, r"\b(edema|oedema)\b"),
        "mass_effect": _state(t, r"\b(mass effect|compress\w*|effac\w*)\b"),
        "midline_shift": _state(t, r"\b(midline (shift|structures?)|shift of (the )?midline)\b"),
        "margins": "ill-defined" if re.search(r"(unclear|ill[- ]defined|poorly defined|indistinct)", lower) else ("well-defined" if re.search(r"well[- ]defined|clear (borders|boundaries|margins)", lower) else None),
    }
