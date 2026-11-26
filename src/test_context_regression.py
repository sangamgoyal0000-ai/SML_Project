"""Offline regression for the Nepal debug report, plus explicit-date controls.
Run with python src/test_context_regression.py in the TruthLens environment.
The NLI policy checks use simulated scores, not measured model accuracy.
"""
import unittest
from unittest.mock import patch
from importlib.util import find_spec
from fact_guard import resolve_relative_date, extract_dates, relevant_sentences
import verify

CLAIM = 'India and Nepal signed eight Memorandums of Understanding (MoUs) in New Delhi on November 23, 2026.'
TITLE = 'India, Nepal sign 8 MoUs, advance six projects to deepen bilateral ties'
MONDAY = 'India and Nepal signed eight Memorandums of Understanding (MoUs) and advanced six infrastructure and connectivity projects following talks between Prime Minister Narendra Modi and his Nepalese counterpart Balendra Shah in New Delhi on Monday.'
ARRIVAL = 'Shah, who arrived in New Delhi on Sunday for a two-day state visit, made his first visit since assuming office in March 2026.'
MISSING_DATE = 'India and Nepal signed eight Memorandums of Understanding (MoUs) spanning space technology, security training, civil service capacity building, health, traditional medicine, sustainable urban development, and agriculture during Nepal Prime Minister Balendra Shah\'s state visit to New Delhi.'
CONTRADICTION = {'entailment': .009, 'neutral': .215, 'contradiction': .776}
SUPPORT = {'entailment': .97, 'neutral': .02, 'contradiction': .01}

def source(*passages, date='2026-11-23', domain='business-standard.com'):
    return {'title': TITLE, 'passages': list(passages), 'evidence_type': 'full_article',
            'article_date': date, 'extracted_publication_date': date, 'trust': .9,
            'url': 'https://' + domain + '/article', 'domain': domain}

class DateTests(unittest.TestCase):
    def test_monday(self):
        text, date = resolve_relative_date(MONDAY, '2026-11-23')
        self.assertEqual(date, '2026-11-23')
        self.assertEqual(extract_dates(text), {'2026-11-23'})
    def test_missing_date(self):
        self.assertEqual(resolve_relative_date(MISSING_DATE, '2026-11-23'), (MISSING_DATE, None))
    def test_other_weekday(self):
        self.assertEqual(resolve_relative_date(MONDAY, '2026-11-24'), (MONDAY, None))
    def test_last_monday(self):
        text = 'The two countries signed eight agreements last Monday.'
        self.assertEqual(resolve_relative_date(text, '2026-11-23'), (text, None))
    def test_no_metadata(self):
        self.assertEqual(resolve_relative_date(MONDAY, None), (MONDAY, None))
    def test_explicit_wrong_date_preserved(self):
        text = 'The countries signed eight agreements on November 23, 2020.'
        self.assertEqual(resolve_relative_date(text, '2026-11-23'), (text, None))
    def test_quoted_today_not_inferred(self):
        text = 'A minister said, "We signed the agreements today."'
        self.assertEqual(resolve_relative_date(text, '2026-11-23'), (text, None))
    def test_ambiguous_multiple_days(self):
        text = 'The talks started on Sunday and ended on Monday.'
        self.assertEqual(resolve_relative_date(text, '2026-11-23'), (text, None))

class PolicyTests(unittest.TestCase):
    def pairs_without_parser(self, item):
        # Isolate the verifier's date and stance logic from spaCy.
        with patch.object(verify, 'relevant_sentences', side_effect=lambda c,p,**kw:[p]), \
             patch.object(verify, 'evidence_entity_aligned', return_value=True), \
             patch.object(verify, 'build_contextual_premise', side_effect=lambda c,s,t:s), \
             patch.object(verify, 'compare_dated_event', return_value=None):
            return verify.prepare_source_pairs(CLAIM, item)
    def test_snippet(self):
        self.assertEqual(verify.prepare_source_pairs(CLAIM, {'evidence_type':'snippet','snippet':MONDAY}), [])
    def test_no_snippet_sufficiency(self):
        a = {'domain':'a.com', 'evidence_type':'snippet'}
        b = {'domain':'b.com', 'evidence_type':'snippet'}
        self.assertFalse(verify.sufficient_evidence([a,b], CLAIM))
    def test_monday_context_and_abstention(self):
        pair, = self.pairs_without_parser(source(MONDAY))
        self.assertIn('November 23, 2026', pair['premise'])
        self.assertEqual(pair['passage'], MONDAY)
        self.assertEqual(verify.evaluate_passage(pair, CONTRADICTION)['stance'], 'neutral')
        self.assertEqual(verify.evaluate_passage(pair, SUPPORT)['stance'], 'supports')
    def test_no_date_is_neutral(self):
        pair, = self.pairs_without_parser(source(MISSING_DATE))
        self.assertEqual(verify.evaluate_passage(pair, CONTRADICTION)['stance'], 'neutral')
        self.assertEqual(verify.evaluate_passage(pair, SUPPORT)['stance'], 'neutral')
    def test_search_metadata_not_anchor(self):
        item = source(MONDAY); item.pop('extracted_publication_date')
        pair, = self.pairs_without_parser(item)
        self.assertEqual(pair['rule_result'], 'neutral')
        self.assertIsNone(pair['resolved_date'])
    def test_explicit_contradiction_preserved(self):
        pair, = self.pairs_without_parser(source(CLAIM.replace('2026','2020')))
        self.assertEqual(verify.evaluate_passage(pair, CONTRADICTION)['stance'], 'contradicts')
    def test_simulated_source_verdict(self):
        items = [source(MONDAY), source(MISSING_DATE, domain='moneycontrol.com')]
        with patch.object(verify,'select_evidence',side_effect=[items, []]), \
             patch.object(verify,'prepare_source_pairs',side_effect=lambda c,i:self.pairs_without_parser_inner(c,i)):
            result = verify._verify_one_claim(CLAIM,lambda p,h:CONTRADICTION,lambda c:items,5)
        self.assertEqual(result['verdict'], 'INCONCLUSIVE')
        self.assertEqual(result['signals']['contradicting_sources'], 0)
    def pairs_without_parser_inner(self, claim, item):
        # Prepare using the real function captured outside the mock.
        with patch.object(verify,'prepare_source_pairs',REAL_PREPARE):
            return self.pairs_without_parser(item)

REAL_PREPARE = verify.prepare_source_pairs

@unittest.skipUnless(find_spec('en_core_web_sm'), 'Requires local en_core_web_sm model')
class ActualParserTests(unittest.TestCase):
    def test_arrival_is_not_signing(self):
        self.assertEqual(relevant_sentences(CLAIM, ARRIVAL, title=TITLE), [])
    def test_monday_signing_retained(self):
        pairs = verify.prepare_source_pairs(CLAIM, source(MONDAY))
        self.assertTrue(pairs)
        self.assertEqual(pairs[0]['resolved_date'], '2026-11-23')
    def test_missing_signing_date_is_neutral(self):
        pairs = verify.prepare_source_pairs(CLAIM, source(MISSING_DATE))
        self.assertTrue(pairs)
        self.assertTrue(all(p['rule_result']=='neutral' for p in pairs))
    def test_wrong_explicit_date_still_evaluated(self):
        text = CLAIM.replace('2026','2020')
        pairs = verify.prepare_source_pairs(CLAIM, source(text))
        self.assertTrue(pairs)
        self.assertTrue(any(p['rule_result'] is None for p in pairs))

if __name__ == '__main__':
    unittest.main(verbosity=2)
