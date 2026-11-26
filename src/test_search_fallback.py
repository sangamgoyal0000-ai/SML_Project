import os
import unittest
from unittest.mock import patch, Mock
import retriever as r

class SearchTests(unittest.TestCase):
    def setUp(self):
        r._CACHE.clear()
        self.claim = 'Chandrayaan-3 was launched on July 14, 2023.'
        self.a = r._item('Mission', 'https://www.isro.gov.in/example', 'Test text', 'web')
        self.b = r._item('News', 'https://www.ndtv.com/example', 'Test text', 'web')

    def test_api_request_and_trust(self):
        response = Mock(status_code=200)
        response.json.return_value = {'results': [
            {'url': self.a['url'], 'title': 'Mission', 'content': 'Evidence'},
            {'url': 'https://isro.gov.in.evil.example/abc', 'title': 'Fake'}]}
        with patch.dict(os.environ, {'TAVILY_API_KEY': 'test-key'}), patch('requests.post', return_value=response) as post:
            result = r._search_api('mission', 10, ('isro.gov.in',))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['search_provider'], 'tavily')
        self.assertFalse(post.call_args.kwargs['json']['include_answer'])
        self.assertEqual(post.call_args.kwargs['json']['include_domains'], ['isro.gov.in'])

    def test_api_success_skips_ddgs(self):
        with patch.dict(os.environ, {'TAVILY_API_KEY': 'test-key'}), patch.object(r, '_search_api', return_value=[self.a, self.b]), patch.object(r, '_search_one') as ddgs:
            self.assertEqual(len(r.search_web(self.claim)), 2)
            ddgs.assert_not_called()

    def test_api_failure_uses_fallback(self):
        with patch.dict(os.environ, {'TAVILY_API_KEY': 'test-key'}), patch.object(r, '_search_api', return_value=[]), patch.object(r, '_search_one', return_value=[self.a]) as ddgs:
            self.assertEqual(len(r.search_web(self.claim)), 1)
            self.assertEqual(ddgs.call_count, 2)
            self.assertEqual({call.args[-1] for call in ddgs.call_args_list}, {'duckduckgo', 'brave'})

    def test_no_key_uses_fallback(self):
        with patch.dict(os.environ, {'TAVILY_API_KEY': ''}), patch.object(r, '_search_api') as api, patch.object(r, '_search_one', return_value=[self.b]):
            self.assertEqual(len(r.search_web(self.claim)), 1)
            api.assert_not_called()

    def test_empty_results_not_cached(self):
        with patch.object(r, 'search_web', return_value=[]) as search:
            r.gather_evidence(self.claim, use_factcheck=False)
            r.gather_evidence(self.claim, use_factcheck=False)
            self.assertEqual(search.call_count, 2)

    def test_bad_api_key_fails_safely(self):
        with patch.dict(os.environ, {'TAVILY_API_KEY': 'test-key'}), patch('requests.post', return_value=Mock(status_code=401)):
            self.assertEqual(r._search_api('mission', 5, ('isro.gov.in',)), [])

if __name__ == '__main__':
    unittest.main(verbosity=2)
