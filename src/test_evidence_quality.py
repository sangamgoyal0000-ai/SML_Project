"""Regression cases from pipeline_report_v2. Requires local spaCy model."""
import unittest
from fact_guard import relevant_sentences
from verify import prepare_source_pairs

CLAIM = "Chandrayaan-3 was launched on July 14, 2023."
TITLE = "Chandrayaan-3 Fly-by"
GOOD = "The satellite was successfully launched on-board LVM3 from SDSC SHAR, Sriharikota on July 14, 2023, at 14:35 Hrs."
BAD = "Chandrayaan-3 (CH-3) mission is to demonstrate safe and soft landing on Lunar Surface, demonstrate Rover roving on the Moon and conduct in-situ experiments."

class EvidenceTests(unittest.TestCase):
    def test_snippet_excluded(self):
        self.assertEqual(prepare_source_pairs(CLAIM, {"evidence_type":"snippet","snippet":GOOD}), [])
    def test_empty_article_no_snippet_fallback(self):
        self.assertEqual(prepare_source_pairs(CLAIM, {"evidence_type":"full_article","passages":[],"snippet":GOOD}), [])
    def test_landing_objective_excluded(self):
        self.assertEqual(relevant_sentences(CLAIM, BAD, title=TITLE), [])
    def test_launch_passage_retained(self):
        self.assertTrue(relevant_sentences(CLAIM, GOOD, title=TITLE))
    def test_actual_article_pairs(self):
        pairs = prepare_source_pairs(CLAIM, {"evidence_type":"full_article","title":TITLE,"passages":[GOOD,BAD]})
        self.assertTrue(pairs)
        self.assertTrue(all("launched" in p["passage"].lower() for p in pairs))
    def test_wrong_date_not_filtered(self):
        claim = "Chandrayaan-3 was launched on July 14, 2020."
        self.assertTrue(prepare_source_pairs(claim, {"evidence_type":"full_article","title":TITLE,"passages":[GOOD]}))

if __name__ == "__main__":
    unittest.main(verbosity=2)
