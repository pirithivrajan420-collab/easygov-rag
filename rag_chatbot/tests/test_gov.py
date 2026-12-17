"""Tests for the government-document module (pure Python, no models needed).

Run from the project folder:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import gov  # noqa: E402

NOTICE = (ROOT / "docs" / "sample_recruitment_notice.txt").read_text(encoding="utf-8")
SCHEME = (ROOT / "docs" / "sample_scholarship_scheme.md").read_text(encoding="utf-8")


class ClassifyTests(unittest.TestCase):
    def test_recruitment_notice(self):
        self.assertEqual(gov.classify(NOTICE, "sample_recruitment_notice.txt"), "exam_notice")

    def test_scheme(self):
        self.assertEqual(gov.classify(SCHEME, "sample_scholarship_scheme.md"), "scheme")

    def test_unknown_is_general(self):
        self.assertEqual(gov.classify("Hello world.", "notes.txt"), "general")


class SectionTests(unittest.TestCase):
    def test_numbered_headings_become_sections(self):
        sections, _ = gov.split_sections(NOTICE)
        titles = [t for t, _ in sections]
        self.assertIn("2. ELIGIBILITY CRITERIA", titles)
        self.assertIn("4. APPLICATION FEE", titles)

    def test_numbered_list_is_not_split_into_headings(self):
        sections, _ = gov.split_sections(NOTICE)
        how = dict(sections)["5. HOW TO APPLY"]
        self.assertIn("Visit the official website", how)
        self.assertIn("Submit the form", how)

    def test_chunks_keep_header_and_fit_size(self):
        pieces, last = gov.build_chunks(NOTICE, "Recruitment Notice", "", 500, 80)
        self.assertTrue(pieces)
        for section, chunk in pieces:
            self.assertTrue(chunk.startswith("[Recruitment Notice"))
            self.assertLessEqual(len(chunk), 500)
        fee = [c for s, c in pieces if "FEE" in s]
        self.assertTrue(any("Rs. 500" in c for c in fee))

    def test_section_carries_across_pages(self):
        _, last = gov.split_sections("INTRODUCTION\nSome text here.")
        sections, _ = gov.split_sections("More text on the next page.", last)
        self.assertEqual(sections[0][0], "INTRODUCTION")


class FactTests(unittest.TestCase):
    def test_notice_facts(self):
        f = gov.extract_facts(NOTICE)
        self.assertTrue(any("15 February 2026" in d for d in f["deadlines"]))
        self.assertTrue(any("Rs. 250" in x for x in f["fees"]))
        self.assertTrue(any("32 years" in x for x in f["age_limits"]))
        self.assertTrue(any("Aadhaar" in x for x in f["documents_required"]))
        self.assertIn("helpdesk@spsb.example.gov.in", f["emails"])
        self.assertTrue(any("1800 123 4567" in p for p in f["phones"]))
        self.assertTrue(any("SPSB/REC/2026/04" in r for r in f["reference_numbers"]))
        self.assertTrue(any("spsb.example.gov.in" in w for w in f["websites"]))

    def test_scheme_facts(self):
        f = gov.extract_facts(SCHEME)
        self.assertTrue(any("30 June 2026" in d for d in f["deadlines"]))
        self.assertTrue(any("2,50,000" in x for x in f["eligibility"] + f["fees"]))


class StoreTests(unittest.TestCase):
    def test_roundtrip(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "facts.json"
            self.assertEqual(gov.load_facts(p), {})
            gov.save_record(p, "a.txt", {"title": "A"})
            self.assertEqual(gov.load_facts(p)["a.txt"]["title"], "A")
            gov.remove_record(p, "a.txt")
            self.assertEqual(gov.load_facts(p), {})


if __name__ == "__main__":
    unittest.main()
