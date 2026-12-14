"""Build seven independent BM25 rankings and fuse their competition ranks."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite, log1p
from typing import Literal, TypedDict

ORDERS = tuple(range(2, 9))
RecordKey = tuple[str, int]
Term = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Gram:
    """One window and its half-open UTF-16 span in the original text."""

    order: int
    kind: Literal['word', 'cjk']
    text: str
    start: int
    end: int


class Identity(TypedDict):
    recordId: str
    revision: int


class Match(Identity):
    score: float
    rank: int
    matchedTerms: list[Term]
    sourceSpans: list[tuple[int, int]]


class Fused(Identity):
    fusedRank: int
    fusedScore: float
    routeContributions: dict[int, float]


class Unranked(Identity):
    reason: Literal['no-window-match', 'no-fusion-contribution']


class Ranking(TypedDict):
    rankedRoutes: dict[int, list[Match]]
    fusedCases: list[Fused]
    unranked: list[Unranked]


def competition(scores: Mapping[RecordKey, float]) -> Iterable[tuple[RecordKey, int, float]]:
    """Give equal scores one rank, leaving gaps for the intervening rows."""
    previous: float | None = None
    rank = 0
    for position, (key, score) in enumerate(sorted(scores.items(), key=lambda entry: (-entry[1], entry[0])), 1):
        if score != previous:
            rank = position
            previous = score
        yield key, rank, score


def fuse_routes(
    routes: Mapping[int, Mapping[RecordKey, float]], *, top_k: int,
    k: int = 60, weights: Mapping[int, float] | None = None,
) -> list[Fused]:
    """Keep only positive contributions and include ties at the requested rank depth."""
    weights = {} if weights is None else weights
    if k < 0 or top_k < 1 or any(not isfinite(weight) or weight <= 0 for weight in weights.values()):
        raise ValueError('RRF requires nonnegative k, positive weights and a positive rank depth')
    appearances = Counter(key for route in routes.values() for key in route)
    contributions: dict[RecordKey, dict[int, float]] = defaultdict(dict)
    for order, scores in sorted(routes.items()):
        tied = len(set(scores.values())) <= 1
        for key, rank, _ in competition(scores):
            if not tied or appearances[key] == 1:
                contributions[key][order] = weights.get(order, 1.0) / (k + rank)
    fused = {key: fsum(parts.values()) for key, parts in contributions.items()}
    return [Fused(recordId=key[0], revision=key[1], fusedRank=rank, fusedScore=score,
                  routeContributions=contributions[key])
            for key, rank, score in competition(fused) if rank <= top_k]


def rank_documents(
    query: Sequence[Gram], corpus: Mapping[RecordKey, Sequence[Gram]], candidates: Iterable[RecordKey], *,
    top_k: int, k1: float = 1.2, b: float = 0.75, rrf_k: int = 60, weights: Mapping[int, float] | None = None,
) -> Ranking:
    """Rank only eligible candidates; postings and length statistics cover all authorized records."""
    if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
        raise ValueError('BM25 requires positive k1 and b between zero and one')
    eligible = set(candidates)
    if not eligible <= corpus.keys():
        raise ValueError('Every candidate must identify a revision in the authorized corpus')
    requested: dict[int, Counter[Term]] = {order: Counter() for order in ORDERS}
    for gram in query:
        requested[gram.order][gram.kind, gram.text] += 1
    lengths: dict[int, Counter[RecordKey]] = {order: Counter() for order in ORDERS}
    postings: dict[int, dict[Term, dict[RecordKey, list[tuple[int, int]]]]] = {
        order: defaultdict(lambda: defaultdict(list)) for order in ORDERS
    }
    for key, grams in corpus.items():
        for gram in grams:
            order, term = gram.order, (gram.kind, gram.text)
            lengths[order][key] += 1
            if term in requested[order]:
                postings[order][term][key].append((gram.start, gram.end))
    scores: dict[int, dict[RecordKey, float]] = {}
    ranked: dict[int, list[Match]] = {}
    total = len(corpus)
    for order in ORDERS:
        contributions: dict[RecordKey, list[float]] = defaultdict(list)
        matches: dict[RecordKey, list[Term]] = defaultdict(list)
        spans: dict[RecordKey, list[tuple[int, int]]] = defaultdict(list)
        if total and postings[order]:
            mean = sum(lengths[order].values()) / total
            for term, occurrences in sorted(postings[order].items()):
                df = len(occurrences)
                idf = log1p((total - df + 0.5) / (df + 0.5))
                qtf = requested[order][term]
                for key in eligible.intersection(occurrences):
                    locations = occurrences[key]
                    frequency = len(locations)
                    denom = frequency + k1 * (1 - b + b * lengths[order][key] / mean)
                    contributions[key].append(qtf * idf * frequency * (k1 + 1) / denom)
                    matches[key].append(term)
                    spans[key].extend(locations)
        scores[order] = {key: fsum(parts) for key, parts in contributions.items()}
        ranked[order] = [Match(recordId=key[0], revision=key[1], score=score, rank=rank,
                               matchedTerms=matches[key], sourceSpans=sorted(set(spans[key])))
                         for key, rank, score in competition(scores[order])]
    fused = fuse_routes(scores, top_k=len(eligible) or 1, k=rrf_k, weights=weights)
    matched = {key for route in scores.values() for key in route}
    scored = {(row['recordId'], row['revision']) for row in fused}
    if top_k < 1:
        raise ValueError('Rank depth must be positive')
    return Ranking(rankedRoutes=ranked, fusedCases=[row for row in fused if row['fusedRank'] <= top_k], unranked=[
        Unranked(recordId=key[0], revision=key[1],
                 reason='no-fusion-contribution' if key in matched else 'no-window-match')
        for key in sorted(eligible - scored)
    ])
