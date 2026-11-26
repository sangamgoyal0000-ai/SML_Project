import unittest
from fact_guard import evidence_entity_aligned, compare_dated_event, relevant_sentences, extract_dates

class GuardTests(unittest.TestCase):
    claim = 'Chandrayaan-3 was launched on July 14, 2023.'
    title = 'Chandrayaan-3 mission'
    def test_unrelated(self):
        p = 'In 1975, we launched our first satellite Aryabhatta with the help of the Soviet Union.'
        self.assertFalse(evidence_entity_aligned(self.claim,p,self.title))
        self.assertEqual(relevant_sentences(self.claim,p,title=self.title),[])
    def test_generic_with_other_entities(self):
        p = 'The satellite was successfully launched on-board LVM3 from SDSC SHAR, Sriharikota on July 14, 2023, at 14:35 Hrs.'
        self.assertTrue(evidence_entity_aligned(self.claim,p,self.title))
        self.assertTrue(relevant_sentences(self.claim,p,title=self.title))
    def test_abbreviation(self):
        self.assertTrue(evidence_entity_aligned(self.claim,'CH-3 was launched on July 14, 2023.',self.title))
    def test_other_mission(self):
        self.assertFalse(evidence_entity_aligned(self.claim,'Chandrayaan-1 was launched in 2008.',self.title))
    def test_other_event(self):
        self.assertEqual(relevant_sentences(self.claim,'Chandrayaan-3 landed on August 23, 2023.',title=self.title),[])
    def test_incomplete(self):
        self.assertEqual(compare_dated_event(self.claim,'The Chandrayaan-3 mission was launched on July 14.'),'neutral')
    def test_complete_wrong_date(self):
        self.assertIsNone(compare_dated_event(self.claim,'Chandrayaan-3 was launched on July 14, 2020.'))
    def test_numeric_date(self):
        self.assertEqual(extract_dates('14th July 2023'),{'2023-07-14'})

if __name__=='__main__': unittest.main(verbosity=2)
