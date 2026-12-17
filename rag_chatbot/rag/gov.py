"""Government-document intelligence (no heavy dependencies).

- classify():       guess the document type (recruitment notice, scheme, circular, ...)
- build_chunks():   clause/section-aware chunking; every chunk keeps its section title
- extract_facts():  pull out dates, fees, age limits, eligibility, contacts, reference numbers
- a tiny JSON store so the website can show "key facts" per document

Facts are extracted with simple rules, so always verify them against the original document.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from .chunking import split_text

DOC_TYPES = {
    "exam_notice": "Recruitment & exam notices",
    "scheme": "Government schemes",
    "circular": "Circulars & orders",
    "act_rules": "Acts & rules",
    "form": "Application forms",
    "education": "Education & admissions",
    "general": "Other documents",
}

_KEYWORDS = {
    "exam_notice": ["recruitment", "vacancy", "vacancies", "examination", "admit card", "syllabus",
                    "last date", "age limit", "selection process", "name of post", "pay scale", "advertisement"],
    "scheme": ["scheme", "yojana", "beneficiary", "beneficiaries", "subsidy", "benefit",
               "entitlement", "financial assistance", "eligible families"],
    "circular": ["circular", "office memorandum", "office order", "government order", "g.o.",
                 "subject:", "all departments", "hereby directed"],
    "act_rules": ["act,", "rules,", "enacted", "sub-section", "amendment", "gazette", "hereinafter"],
    "form": ["application form", "name of the applicant", "signature of", "declaration", "tick the", "affix"],
    "education": ["admission", "scholarship", "university", "college", "semester", "tuition",
                  "hostel", "merit list", "entrance"],
}


def classify(text: str, filename: str = "") -> str:
    hay = (filename.replace("_", " ").replace("-", " ") + " " + text[:4000]).lower()
    best, best_score = "general", 0
    for dtype, words in _KEYWORDS.items():
        score = sum(hay.count(w) for w in words)
        if score > best_score:
            best, best_score = dtype, score
    return best if best_score >= 2 else "general"


def pretty_title(filename: str) -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem.islower() else stem


# --------------------------------------------------------------- sections
_KEYWORD_HEADING = re.compile(
    r"^(chapter|section|rule|article|part|annexure|schedule|appendix)\s+[\w.()-]+", re.I
)
_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})[.)]?\s+(\S.*)$")



def _is_successor(a: str, b: str) -> bool:
    """True if numbering b directly follows a at the same level (2 -> 3, 1.2 -> 1.3)."""
    try:
        na, nb = [int(x) for x in a.split(".")], [int(x) for x in b.split(".")]
    except ValueError:
        return False
    return len(na) == len(nb) and na[:-1] == nb[:-1] and nb[-1] == na[-1] + 1


def _heading_at(lines: list[str], i: int) -> bool:
    s = lines[i].strip()
    if not s or len(s) > 100:
        return False
    if s.startswith("#"):
        return True
    if _KEYWORD_HEADING.match(s) and not s.endswith("."):
        return True
    m = _NUMBERED.match(s)
    if m:
        rest = m.group(2)
        if not rest[0].isupper() or rest.endswith((".", ";", ",")) or len(rest.split()) > 10:
            return False
        # "1. Visit site / 2. Register" is a list (next line is the next number);
        # "5. HOW TO APPLY / 1. Visit site" or "2. Fees / 2.1 ..." is a heading.
        for nxt in lines[i + 1 :]:
            if nxt.strip():
                m2 = _NUMBERED.match(nxt.strip())
                return not (m2 and _is_successor(m.group(1), m2.group(1)))
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and s.isupper() and len(s.split()) <= 12


def _clean_title(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lstrip("#").strip())[:120]


def split_sections(text: str, initial_title: str = "") -> tuple[list[tuple[str, str]], str]:
    """Return ([(section_title, body)], last_title)."""
    lines = text.replace("\r\n", "\n").split("\n")
    sections: list[tuple[str, str]] = []
    title, buf = initial_title, []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((title, body))
        buf.clear()

    for i, line in enumerate(lines):
        if _heading_at(lines, i):
            flush()
            title = _clean_title(line)
        else:
            buf.append(line)
    flush()
    return sections, title


def build_chunks(
    text: str, doc_title: str, initial_section: str, size: int, overlap: int
) -> tuple[list[tuple[str, str]], str]:
    """Return ([(section, chunk_text_with_header)], last_section)."""
    sections, last = split_sections(text, initial_section)
    out: list[tuple[str, str]] = []
    for section, body in sections:
        header = f"[{doc_title} › {section}]\n" if section else f"[{doc_title}]\n"
        budget = max(200, size - len(header))
        for chunk in split_text(body, budget, min(overlap, budget // 4)):
            out.append((section, header + chunk))
    return out, last


# ------------------------------------------------------------------ facts
_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
_DATE = re.compile(
    rf"\b(?:\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})[a-z]*\.?,?\s+\d{{4}}"
    rf"|(?:{_MONTHS})[a-z]*\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}})\b",
    re.I,
)
_MONEY = re.compile(r"(?:₹|Rs\.?|INR)\s?\d[\d,]*(?:\.\d+)?", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\")]+|\b[\w-]+(?:\.[\w-]+)*\.(?:gov|nic)\.in(?:/[^\s<>\")]*)?", re.I)
_PHONE = re.compile(r"(?<![\d-])(?:\+91[\s-]?)?(?:1800[\s-]?\d{3}[\s-]?\d{4}|[6-9]\d{9})(?![\d-])")
_REF = re.compile(r"\b(?:F\.?\s?No\.?|No\.?|Ref(?:erence)?\.?(?:\s?No\.?)?|Advt\.?\s?No\.?)\s*[:.]?\s*([A-Z0-9][\w./()-]{4,40})")

_DEADLINE_KW = ("last date", "deadline", "closing date", "apply by", "apply before", "due date",
                "on or before", "commence", "start date", "opening date", "exam date",
                "date of examination", "registration", "date of")
_ELIG_KW = ("eligib", "qualification", "must be", "should be", "must have", "should have",
            "domicile", "citizen", "resident")
_DOC_KW = ("aadhaar", "aadhar", "marksheet", "photograph", "income proof", "income certificate",
           "caste certificate", "domicile certificate", "bank account", "passbook", "ration card",
           "documents required", "required documents", "self-attested")
_AGE = re.compile(r"\bage\b", re.I)
_YEARS = re.compile(r"\d{2}\s*(?:years|yrs)", re.I)


def _uniq(items: list[str], limit: int) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = it.lower()
        if key not in seen:
            seen.add(key)
            out.append(it)
        if len(out) >= limit:
            break
    return out


def extract_facts(text: str) -> dict[str, list[str]]:
    lines = [re.sub(r"\s+", " ", ln.strip().lstrip("-*•").strip())[:220] for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    deadlines, fees, ages, elig, docs = [], [], [], [], []
    for ln in lines:
        low = ln.lower()
        if _DATE.search(ln) and any(k in low for k in _DEADLINE_KW):
            deadlines.append(ln)
        if _MONEY.search(ln):  # any line with an amount (fees, pay, benefits)
            fees.append(ln)
        if _AGE.search(ln) and _YEARS.search(ln):
            ages.append(ln)
        is_heading = re.sub(r"[\d.\s]", "", ln).isupper()
        if any(k in low for k in _ELIG_KW) and not is_heading:
            elig.append(ln)
        if any(k in low for k in _DOC_KW):
            docs.append(ln)

    def clean(v: str) -> str:
        return v.rstrip(".,;:)")

    return {
        "deadlines": _uniq(deadlines, 8),
        "fees": _uniq(fees, 8),
        "age_limits": _uniq(ages, 6),
        "eligibility": _uniq(elig, 8),
        "documents_required": _uniq(docs, 10),
        "emails": _uniq(_EMAIL.findall(text), 6),
        "websites": _uniq([clean(u) for u in _URL.findall(text)], 6),
        "phones": _uniq([p.strip() for p in _PHONE.findall(text)], 6),
        "reference_numbers": _uniq([clean(r) for r in _REF.findall(text)], 5),
    }


# -------------------------------------------------------------- facts store
_lock = threading.Lock()


def load_facts(path: Path) -> dict:
    with _lock:
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}


def _write(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def save_record(path: Path, source: str, record: dict) -> None:
    data = load_facts(path)
    with _lock:
        data[source] = record
        _write(path, data)


def remove_record(path: Path, source: str) -> None:
    data = load_facts(path)
    with _lock:
        if data.pop(source, None) is not None:
            _write(path, data)


def clear(path: Path) -> None:
    with _lock:
        _write(path, {})
