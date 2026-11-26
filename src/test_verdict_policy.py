import unittest
from unittest.mock import patch
import verify

CLAIM='Chandrayaan-3 was launched on July 14, 2023.'

def source(domain, stance='supports', passage=CLAIM, score=.98):
    return {'domain':domain,'stance':stance,'stance_score':score,'relevance':.95,
            'evidence_type':'full_article','trust':.9,'passage':passage,'url':'https://'+domain+'/article'}

class PolicyTests(unittest.TestCase):
    def test_primary(self):
        self.assertTrue(verify.sufficient_evidence([source('isro.gov.in')],CLAIM))
    def test_unscoped(self):
        self.assertFalse(verify.sufficient_evidence([source('nasa.gov')],CLAIM))
    def test_partial_date(self):
        self.assertFalse(verify.sufficient_evidence([source('isro.gov.in',passage='Chandrayaan-3 launched July 14.')],CLAIM))
    def test_one_news(self):
        self.assertFalse(verify.sufficient_evidence([source('ndtv.com')],CLAIM))
    def test_two_domains(self):
        self.assertTrue(verify.sufficient_evidence([source('ndtv.com'),source('bbc.com')],CLAIM))
    def test_incomplete_guard(self):
        result=verify.evaluate_passage({'rule_result':'neutral'}, {'entailment':.01,'neutral':.01,'contradiction':.98})
        self.assertEqual(result['stance'],'neutral')
        self.assertEqual(result['scores']['contradiction'],.98)
    def test_conflict(self):
        a,b=source('isro.gov.in'),source('ndtv.com','contradicts','A conflicting statement with a different date.')
        with patch.object(verify,'select_evidence',return_value=[a,b]), patch.object(verify,'prepare_source_pairs',return_value=[{'premise':'p','hypothesis':'h'}]), patch.object(verify,'run_nli_predictions',return_value=[None,None]), patch.object(verify,'evaluate_source',side_effect=[a,b]):
            self.assertEqual(verify._verify_one_claim(CLAIM,None,lambda c:[a,b],5)['verdict'],'MIXED EVIDENCE')

if __name__=='__main__': unittest.main(verbosity=2)
