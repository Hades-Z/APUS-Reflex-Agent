"""Exercise the private JSON-RPC request and response contract."""

from io import BytesIO
import json
import unittest

from dsh_continuum_normalization.worker import serve


class WorkerTest(unittest.TestCase):
    def test_ranks_only_the_requested_revision_without_echoing_full_text(self) -> None:
        def call(request_id: int, method: str, params: dict) -> bytes:
            return json.dumps({'id': request_id, 'jsonrpc': '2.0', 'method': method, 'params': params}).encode() + b'\n'

        corpus = [{'recordId': 'a', 'revision': 1, 'content': 'train service'},
                  {'recordId': 'b', 'revision': 1, 'content': 'train service private suffix'}]
        request = {'version': 1, 'query': 'train service', 'topK': 1, 'corpus': corpus,
                   'candidates': [{'recordId': 'a', 'revision': 1}]}
        source = BytesIO(call(1, 'continuum.rank', {**request, 'candidates': [{'recordId': 'a', 'revision': 2}]})
                         + call(2, 'continuum.rank', request))
        response = BytesIO()
        serve(source, response, max_frame_bytes=8192, max_grams=128)
        rejected, accepted = map(json.loads, response.getvalue().splitlines())
        self.assertEqual(rejected['error']['code'], -32602)
        self.assertEqual(accepted['id'], 2)
        self.assertEqual([row['recordId'] for row in accepted['result']['fusedCases']], ['a'])
        self.assertNotIn(b'private suffix', response.getvalue())

    def test_input_window_and_response_errors_are_distinct_without_text(self) -> None:
        def classify(params: dict, *, limit: int = 1000) -> dict:
            frame = {'id': 7, 'jsonrpc': '2.0', 'method': 'continuum.rank', 'params': params}
            source = BytesIO(json.dumps(frame).encode() + b'\n')
            response = BytesIO()
            serve(source, response, max_frame_bytes=1024, max_grams=limit)
            self.assertNotIn(b'private', response.getvalue())
            return json.loads(response.getvalue())['error']

        record = {'recordId': 'a', 'revision': 1, 'content': 'private red green blue yellow ' * 10}
        request = {'version': 1, 'query': 'red green blue yellow', 'topK': 1,
                   'corpus': [record], 'candidates': [{'recordId': 'a', 'revision': 1}]}
        self.assertEqual(classify({**request, 'topK': 0})['data']['reason'], 'invalid-input')
        self.assertEqual(classify(request, limit=1)['data']['reason'], 'window-budget')
        self.assertEqual(classify(request, limit=6)['data']['reason'], 'window-budget')
        self.assertEqual(classify(request)['data']['reason'], 'response-frame-budget')

    def test_refuses_an_overlong_frame_without_reading_a_full_line(self) -> None:
        source = BytesIO(b' ' * 4000 + b'\n')
        response = BytesIO()
        with self.assertRaisesRegex(ValueError, 'frame budget'):
            serve(source, response, max_frame_bytes=1024, max_grams=128)
        self.assertEqual(source.tell(), 1025)
        self.assertEqual(response.getvalue(), b'')
