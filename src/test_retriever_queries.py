import unittest
from retriever import build_queries, lookup_trust

class QueryTests(unittest.TestCase):
    def test_neutral_date(self):
        q = build_queries('Chandrayaan-3 was launched on July 14, 2020.')
        self.assertTrue(any('2020' not in x and 'Chandrayaan-3' in x for x in q))
    def test_scoped_source(self):
        self.assertTrue(any('site:isro.gov.in' in x for x in build_queries('Chandrayaan-3 launched in 2023.')))
    def test_no_default_domain(self):
        self.assertFalse(any('site:' in x for x in build_queries('The Titanic sank in 1912.')))
    def test_domain_boundary(self):
        self.assertEqual(lookup_trust('https://isro.gov.in.example.com')[1],0)
        self.assertEqual(lookup_trust('https://new1.isro.gov.in')[0],'isro.gov.in')

if __name__=='__main__': unittest.main(verbosity=2)
