"""Objective 1: Extract email addresses and phone numbers from sample resumes using regex."""

import json
import re
from pathlib import Path

EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_PATTERN = re.compile(
    r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3,5}[\s.-])\d{3,5}(?:[\s.-]\d{3,5})?"
)


def extract_contacts(text: str) -> dict:
    emails = sorted(set(EMAIL_PATTERN.findall(text)))
    raw_phones = PHONE_PATTERN.findall(text)
    phones = []
    for p in raw_phones:
        cleaned = re.sub(r"\s+", " ", p).strip(" -.")
        digits = re.sub(r"\D", "", cleaned)
        if 8 <= len(digits) <= 13 and cleaned not in phones:
            phones.append(cleaned)
    return {"emails": emails, "phone_numbers": phones}


def main():
    base = Path(__file__).parent
    resume_dir = base / "sample_resumes"
    results = []

    for path in sorted(resume_dir.glob("*.txt")):
        content = path.read_text(encoding="utf-8")
        candidate_name = content.splitlines()[0].strip() if content.splitlines() else path.stem
        extracted = extract_contacts(content)
        results.append(
            {
                "file": path.name,
                "candidate": candidate_name,
                "emails": extracted["emails"],
                "phone_numbers": extracted["phone_numbers"],
            }
        )

    out_path = base / "output.json"
    out_path.write_text(json.dumps({"resumes": results}, indent=2), encoding="utf-8")
    print(f"Extracted contact details from {len(results)} resumes -> {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
