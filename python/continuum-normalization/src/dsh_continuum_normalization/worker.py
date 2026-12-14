"""Serve bounded Continuum ranking requests on a private JSON-RPC stream."""

import argparse
from collections.abc import Mapping
import json
import sys
from typing import BinaryIO
from unicodedata import unidata_version

import regex

from .ngrams import ngrams
from .ranking import Gram, RecordKey, Ranking, rank_documents

PROTOCOL_VERSION = 1


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError('Expected an object')
    return value


def _record_key(record: Mapping) -> RecordKey:
    name = record.get('recordId')
    revision = record.get('revision')
    if not isinstance(name, str) or not name or type(revision) is not int or revision < 1:
        raise ValueError('Expected a record ID and a positive revision')
    return name, revision


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError('Expected Unicode text')
    return value


def _rank(params: Mapping, max_grams: int) -> Ranking:
    top_k = params.get('topK')
    records = params.get('corpus')
    candidates = params.get('candidates')
    if type(top_k) is not int or top_k < 1 or not isinstance(records, list) or not isinstance(candidates, list):
        raise ValueError('Expected topK and arrays of corpus records and candidate revisions')
    query = ngrams(_text(params.get('query')), max_grams=max_grams)
    remaining = max_grams - len(query)
    corpus: dict[RecordKey, list[Gram]] = {}
    for entry in records:
        record = _object(entry)
        key = _record_key(record)
        if key in corpus:
            raise ValueError('Duplicate corpus revision')
        grams = ngrams(_text(record.get('content')), max_grams=max(1, remaining))
        if len(grams) > remaining:
            raise ValueError('Corpus exceeds the window budget')
        corpus[key] = grams
        remaining -= len(grams)
    return rank_documents(query, corpus, (_record_key(_object(item)) for item in candidates), top_k=top_k)


def _rank_payload(params: Mapping, max_grams: int) -> dict:
    result = _rank(params, max_grams)
    routes = {order: {(row['recordId'], row['revision']): row['sourceSpans'] for row in entries}
              for order, entries in result['rankedRoutes'].items()}
    fused = []
    for row in result['fusedCases']:
        key = (row['recordId'], row['revision'])
        # A span from a suppressed route must not determine the excerpt.
        spans = (span for order in row['routeContributions'] for span in routes[order][key])
        start, end = min(spans, key=lambda span: (span[0], span[1]))
        fused.append({**row, 'matchSpan': {'start': start, 'end': end}})
    return {**result, 'fusedCases': fused, 'version': PROTOCOL_VERSION}


def serve(source: BinaryIO, output: BinaryIO, *, max_frame_bytes: int, max_grams: int) -> None:
    """Process one complete request at a time; reject over-budget input or output."""
    def send(frame: dict) -> None:
        output.write(json.dumps(frame, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode() + b'\n')
        output.flush()

    while line := source.readline(max_frame_bytes + 1):
        if len(line) > max_frame_bytes or not line.endswith(b'\n'):
            raise ValueError('JSON-RPC input exceeds the frame budget or ended without a newline')
        envelope: dict = {'jsonrpc': '2.0', 'id': None}
        try:
            message = _object(json.loads(line.decode('utf-8')))
            if message.get('jsonrpc') != '2.0' or not isinstance(message.get('id'), (str, int)):
                raise ValueError('Expected a JSON-RPC 2.0 request with an ID')
            envelope['id'] = message['id']
            params = _object(message.get('params'))
            if params.get('version') != PROTOCOL_VERSION:
                raise ValueError('Unsupported Continuum ranking protocol version')
            if message.get('method') == 'continuum.normalizerInfo':
                result: dict = {'version': PROTOCOL_VERSION, 'unicodeVersion': unidata_version, 'regexVersion': regex.__version__}
            elif message.get('method') == 'continuum.rank':
                result = _rank_payload(params, max_grams)
            else:
                send({**envelope, 'error': {'code': -32601, 'message': 'Unknown Continuum method'}})
                continue
            encoded = json.dumps({**envelope, 'result': result}, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
            if len(encoded) + 1 > max_frame_bytes:
                raise ValueError('Ranking response exceeds the frame budget')
            output.write(encoded + b'\n')
            output.flush()
        except (ValueError, UnicodeError):
            # Invalid Unicode or text budgets must not echo record text into diagnostics.
            send({**envelope, 'error': {'code': -32602, 'message': 'Invalid Continuum input or ranking budget exceeded'}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-frame-bytes', type=int, required=True)
    parser.add_argument('--max-grams', type=int, required=True)
    limits = parser.parse_args()
    if limits.max_frame_bytes < 1024 or limits.max_grams < 1:
        parser.error('Expected at least 1024 frame bytes and a positive window budget')
    try:
        serve(sys.stdin.buffer, sys.stdout.buffer, max_frame_bytes=limits.max_frame_bytes, max_grams=limits.max_grams)
    except ValueError as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
