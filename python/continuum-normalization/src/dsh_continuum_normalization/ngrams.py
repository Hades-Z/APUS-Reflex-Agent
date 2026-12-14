"""Form overlapping CJK character and Latin word windows with original offsets."""

from collections.abc import Iterator, Sequence
from typing import Literal
from unicodedata import normalize

import regex

from .ranking import Gram, ORDERS

_GRAPHEME = regex.compile(r'\X')
_CJK = regex.compile(
    r'(?V1)[[\p{L}\p{M}\p{N}]&&[\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}\p{scx=Hangul}]]'
)
_WORD = regex.compile(r'(?V1)[[\p{L}&&\p{scx=Latin}]\p{M}\p{N}]')
_SEPARATOR = regex.compile(r'[\p{P}\s]')
Unit = tuple[str, int, int]
Kind = Literal['word', 'cjk']


def _folded(text: str) -> Iterator[Unit]:
    # Compatibility decomposition can make adjacent original graphemes compose.
    decomposed: list[str] = []
    source: list[tuple[int, int]] = []
    offset = 0
    for segment in _GRAPHEME.finditer(text):
        original = segment[0]
        end = offset + len(original.encode('utf-16-le')) // 2
        value = normalize('NFKD', original)
        decomposed.append(value)
        source.extend([(offset, end)] * len(value))
        offset = end
    for segment in _GRAPHEME.finditer(''.join(decomposed)):
        start, end = source[segment.start()][0], source[segment.end() - 1][1]
        for char in normalize('NFC', segment[0]).casefold():
            yield char, start, end


def _runs(text: str) -> Iterator[tuple[Kind, list[Unit]]]:
    run: list[Unit] = []
    word: list[Unit] = []
    for char, start, end in _folded(text):
        if _CJK.fullmatch(char):
            if word:
                run.append((''.join(item[0] for item in word), word[0][1], word[-1][2]))
                word = []
            if run and kind != 'cjk':
                yield kind, run
                run = []
            kind = 'cjk'
            run.append((char, start, end))
        elif _WORD.fullmatch(char):
            if run and kind != 'word':
                yield kind, run
                run = []
            kind = 'word'
            word.append((char, start, end))
        else:
            if word:
                run.append((''.join(item[0] for item in word), word[0][1], word[-1][2]))
                word = []
            if run and (kind == 'cjk' or not _SEPARATOR.fullmatch(char)):
                yield kind, run
                run = []
    if word:
        run.append((''.join(item[0] for item in word), word[0][1], word[-1][2]))
    if run:
        yield kind, run


def ngrams(text: str, orders: Sequence[int] = ORDERS, *, max_grams: int) -> list[Gram]:
    """Return complete windows, or reject the entire text when the limit is exceeded."""
    if max_grams < 1 or not orders or len(set(orders)) != len(orders) or any(n not in ORDERS for n in orders):
        raise ValueError('Expected unique window orders from 2 to 8 and a positive limit')
    grams: list[Gram] = []
    for kind, units in _runs(text):
        glue = '' if kind == 'cjk' else ' '
        for order in orders:
            for start in range(len(units) - order + 1):
                if len(grams) >= max_grams:
                    raise ValueError(f'Text exceeds {max_grams} windows at UTF-16 offset {units[start][1]}')
                window = units[start:start + order]
                grams.append(Gram(order, kind, glue.join(unit[0] for unit in window), window[0][1], window[-1][2]))
    return grams
