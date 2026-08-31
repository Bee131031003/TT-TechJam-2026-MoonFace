from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Mapping, Sequence


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
QUERY_STOPWORDS = {
    "a", "about", "actually", "an", "and", "are", "as", "ask", "at", "attribute", "be", "but",
    "by", "for", "from", "have", "i", "in", "is", "it", "key", "looking",
    "earlier", "ignore", "me", "my", "need", "of", "on", "one", "options", "or", "please", "preference",
    "quite", "requirement", "right", "some", "specific", "still", "that", "the",
    "this", "those", "to", "want", "with", "would", "you", "yet", "exploring",
    "budget", "around", "approximately", "roughly", "under", "below", "less",
    "than", "most", "maximum", "max", "up", "avoid", "except", "not", "don", "what",
}
NEGATABLE_VALUES = {
    "black", "white", "blue", "red", "pink", "green", "brown", "gray", "grey",
    "purple", "yellow", "orange", "cotton", "polyester", "nylon", "leather",
    "wool", "spandex", "silk", "rayon", "fabric",
}
SEARCH_FIELDS = ("title", "categories", "features", "details", "description", "store")
NEGATION_MARKERS = {"not", "no", "without", "non"}
DETAIL_KEY_MARKERS = {
    "brand": ("brand", "manufacturer"),
    "color": ("color", "colour"),
    "material": ("material", "fabric"),
    "size": ("size", "dimension"),
    "feature": ("feature", "capability"),
    "use_case": ("use case", "use_case", "activity"),
}

AROUND_BUDGET_RE = re.compile(
    r"\b(?:around|about|approximately|roughly)\s*\$?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
MAXIMUM_BUDGET_RE = re.compile(
    r"\b(?:under|below|less\s+than|at\s+most|up\s+to|max(?:imum)?)\s*\$?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
DIRECT_EXCLUSION_RE = re.compile(
    r"\b(?:avoid|except)\s+(?:the\s+)?([a-z0-9][a-z0-9-]*)",
    re.IGNORECASE,
)
DONT_WANT_RE = re.compile(
    r"\b(?:do\s+not|don't)\s+want\s+(?:a\s+|an\s+|the\s+)?([a-z0-9][a-z0-9-]*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BudgetConstraint:
    kind: str
    value: float


@dataclass(frozen=True)
class RerankIntent:
    query: str
    intent_mode: str = "uncertain"
    budget: BudgetConstraint | None = None
    excluded_terms: tuple[str, ...] = ()
    positive_terms: tuple[str, ...] = ()
    # Values within one key are OR alternatives; distinct keys combine with
    # AND. V1 cannot express two independently mandatory clauses for one key.
    hard_constraints: Mapping[str, Sequence[str]] = field(default_factory=dict)
    user_profile: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate:
    parent_asin: str
    product: Mapping[str, object]
    retrieval_rank: int | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None


def _default_field_weights() -> dict[str, float]:
    return {
        "title": 1.0,
        "categories": 0.9,
        "features": 0.7,
        "details": 0.65,
        "description": 0.4,
        "store": 0.15,
    }


@dataclass(frozen=True)
class ScoringConfig:
    candidate_pool_size: int = 50
    retrieval_weight: float = 0.55
    query_coverage_weight: float = 0.45
    budget_compatible_boost: float = 0.15
    budget_violation_penalty: float = 0.30
    negative_violation_penalty: float = 0.35
    around_budget_small_upper_bound: float = 1_000.0
    around_budget_medium_upper_bound: float = 10_000.0
    around_budget_small_acceptance: float = 0.35
    around_budget_medium_acceptance: float = 0.25
    around_budget_large_acceptance: float = 0.15
    # Explicit legacy values opt back into the former bucketed behavior.
    around_budget_match_tolerance: float | None = None
    around_budget_violation_tolerance: float | None = None
    field_weights: Mapping[str, float] = field(default_factory=_default_field_weights)


@dataclass(frozen=True)
class PolicyConfig:
    browsing_relevance_weight: float = 0.90
    browsing_redundancy_weight: float = 0.10
    protected_prefix: int = 3
    rerank_pool_size: int = 20
    near_tie_threshold: float = 0.05
    promotion_boundary: int = 10
    promotion_min_redundancy_gain: float = 0.10
    title_similarity_weight: float = 0.40
    category_similarity_weight: float = 0.30
    feature_similarity_weight: float = 0.20
    store_similarity_weight: float = 0.10


@dataclass(frozen=True)
class CandidateSignals:
    retrieval_rank_signal: float
    query_coverage: float
    field_coverages: Mapping[str, float]
    query_terms: tuple[str, ...]
    matched_query_terms: tuple[str, ...]
    budget_compatible: float
    budget_violation: float
    negative_violation: float
    matched_exclusions: tuple[str, ...]


@dataclass(frozen=True)
class BaseScore:
    weighted_contributions: Mapping[str, float]
    base_relevance_score: float


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    signals: CandidateSignals
    weighted_contributions: Mapping[str, float]
    base_relevance_score: float


@dataclass(frozen=True)
class _PolicyCandidate:
    scored: ScoredCandidate
    base_rank: int
    normalized_relevance: float
    constraint_quality: tuple[int, int]
    band_index: int = 0
    band_size: int = 0


@dataclass(frozen=True)
class RankedCandidate:
    candidate: Candidate
    signals: CandidateSignals
    weighted_contributions: Mapping[str, float]
    base_relevance_score: float
    base_score_rank: int
    policy_adjustments: Mapping[str, float]
    final_score: float
    final_rank: int


DEFAULT_CONFIG = ScoringConfig()
DEFAULT_POLICY_CONFIG = PolicyConfig()


def _tokens(value: object) -> set[str]:
    if value is None:
        text = ""
    elif isinstance(value, Mapping):
        text = " ".join(f"{key} {item}" for key, item in value.items())
    elif isinstance(value, (list, tuple, set)):
        text = " ".join(str(item) for item in value)
    else:
        text = str(value)
    return {token.lower() for token in TOKEN_RE.findall(text)}


class ConstraintState(str, Enum):
    SATISFIED = "satisfied"
    UNKNOWN = "unknown"
    VIOLATED = "violated"


def _text_values(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [str(item) for item in value.values() if item not in (None, "")]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item not in (None, "")]
    return [] if value == "" else [str(value)]


def _contains_positive_value(text: str, acceptable_value: str) -> bool:
    haystack = [token.lower() for token in TOKEN_RE.findall(text)]
    needle = [token.lower() for token in TOKEN_RE.findall(acceptable_value)]
    if not needle:
        return False
    for start in range(len(haystack) - len(needle) + 1):
        if haystack[start:start + len(needle)] != needle:
            continue
        marker_is_required = needle[0] in NEGATION_MARKERS
        locally_negated = start > 0 and haystack[start - 1] in NEGATION_MARKERS
        if marker_is_required or not locally_negated:
            return True
    return False


def _matching_detail_values(
    product: Mapping[str, object],
    markers: Sequence[str],
) -> list[str]:
    details = product.get("details")
    if not isinstance(details, Mapping):
        return []
    normalized_markers = tuple(marker.lower().replace("_", " ") for marker in markers)
    return [
        str(value)
        for key, value in details.items()
        if value not in (None, "")
        and any(
            marker in str(key).lower().replace("_", " ")
            for marker in normalized_markers
        )
    ]


def _constraint_evidence(
    constraint_key: str,
    candidate: Candidate,
) -> tuple[list[str], list[str]]:
    product = candidate.product
    key = constraint_key.lower().replace("-", "_").strip()
    if key == "brand":
        primary = (
            _text_values(product.get("store"))
            + _matching_detail_values(product, DETAIL_KEY_MARKERS[key])
        )
        fallback_fields = ("title",)
    elif key == "category":
        primary = _text_values(product.get("categories"))
        fallback_fields = ("title",)
    elif key in DETAIL_KEY_MARKERS:
        primary = _matching_detail_values(product, DETAIL_KEY_MARKERS[key])
        fallback_fields = {
            "color": ("title", "features"),
            "material": ("features", "title"),
            "size": ("title", "features"),
            "feature": ("features", "description"),
            "use_case": ("categories", "title", "features", "description"),
        }[key]
    else:
        primary = _matching_detail_values(product, (key,))
        fallback_fields = (
            "title",
            "categories",
            "features",
            "description",
            "store",
        )
    fallback = [
        text
        for field_name in fallback_fields
        for text in _text_values(product.get(field_name))
    ]
    return primary, fallback


def evaluate_hard_constraint(
    constraint_key: str,
    acceptable_values: Sequence[str],
    candidate: Candidate,
) -> ConstraintState:
    accepted = [str(value) for value in acceptable_values if str(value).strip()]
    if not accepted:
        return ConstraintState.UNKNOWN
    primary, fallback = _constraint_evidence(constraint_key, candidate)
    if primary:
        return (
            ConstraintState.SATISFIED
            if any(
                _contains_positive_value(text, value)
                for text in primary
                for value in accepted
            )
            else ConstraintState.VIOLATED
        )
    return (
        ConstraintState.SATISFIED
        if any(
            _contains_positive_value(text, value)
            for text in fallback
            for value in accepted
        )
        else ConstraintState.UNKNOWN
    )


def _constraint_quality(
    intent: RerankIntent,
    candidate: Candidate,
) -> tuple[int, int]:
    states = [
        evaluate_hard_constraint(key, values, candidate)
        for key, values in intent.hard_constraints.items()
    ]
    return (
        sum(state is ConstraintState.VIOLATED for state in states),
        sum(state is ConstraintState.UNKNOWN for state in states),
    )


def _query_terms(intent: RerankIntent) -> tuple[str, ...]:
    if intent.positive_terms:
        source = intent.positive_terms
    else:
        source = tuple(token.lower() for token in TOKEN_RE.findall(intent.query))
    exclusions = set(intent.excluded_terms)
    return tuple(dict.fromkeys(
        token for token in source
        if len(token) > 1
        and not token.isdigit()
        and token not in QUERY_STOPWORDS
        and token not in exclusions
    ))


def _parse_budget(message: str) -> BudgetConstraint | None:
    around = AROUND_BUDGET_RE.search(message)
    if around:
        return BudgetConstraint(kind="around", value=float(around.group(1)))
    maximum = MAXIMUM_BUDGET_RE.search(message)
    if maximum:
        return BudgetConstraint(kind="maximum", value=float(maximum.group(1)))
    return None


def _parse_exclusions(message: str) -> tuple[str, ...]:
    lowered = message.lower()
    found = [match.group(1).lower() for match in DIRECT_EXCLUSION_RE.finditer(lowered)]
    found.extend(match.group(1).lower() for match in DONT_WANT_RE.finditer(lowered))
    for value in NEGATABLE_VALUES:
        if re.search(rf"\bnot\s+{re.escape(value)}\b", lowered):
            found.append(value)
    return tuple(dict.fromkeys(found))


def intent_from_message(
    user_message: str,
    user_profile: Mapping[str, object] | None = None,
    intent_mode: str = "uncertain",
) -> RerankIntent:
    return RerankIntent(
        query=user_message,
        intent_mode=intent_mode if intent_mode in {"buying", "browsing", "uncertain"} else "uncertain",
        budget=_parse_budget(user_message),
        excluded_terms=_parse_exclusions(user_message),
        user_profile=dict(user_profile or {}),
    )


def _around_budget_acceptance_fraction(target: float, config: ScoringConfig) -> float:
    if target < config.around_budget_small_upper_bound:
        return config.around_budget_small_acceptance
    if target < config.around_budget_medium_upper_bound:
        return config.around_budget_medium_acceptance
    return config.around_budget_large_acceptance


def _budget_signals(
    budget: BudgetConstraint | None,
    raw_price: object,
    config: ScoringConfig,
) -> tuple[float, float]:
    if budget is None or raw_price in (None, ""):
        return 0.0, 0.0
    try:
        price = float(raw_price)
    except (TypeError, ValueError):
        return 0.0, 0.0

    target = budget.value
    if not math.isfinite(price) or price < 0 or not math.isfinite(target) or target <= 0:
        return 0.0, 0.0
    if budget.kind == "maximum":
        return (1.0, 0.0) if price <= target else (0.0, 1.0)
    if budget.kind != "around":
        return 0.0, 0.0

    relative_difference = abs(price - target) / target
    if (
        config.around_budget_match_tolerance is not None
        or config.around_budget_violation_tolerance is not None
    ):
        match_tolerance = config.around_budget_match_tolerance
        violation_tolerance = config.around_budget_violation_tolerance
        if match_tolerance is None:
            match_tolerance = 0.20
        if violation_tolerance is None:
            violation_tolerance = 0.50
        if relative_difference <= match_tolerance:
            return 1.0, 0.0
        if relative_difference > violation_tolerance:
            return 0.0, 1.0
        return 0.0, 0.0

    acceptance = _around_budget_acceptance_fraction(target, config)
    if acceptance <= 0:
        return 0.0, 0.0
    compatible = max(0.0, 1.0 - relative_difference / acceptance)
    violation = min(max((relative_difference - acceptance) / acceptance, 0.0), 1.0)
    return compatible, violation


def extract_signals(
    intent: RerankIntent,
    candidate: Candidate,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> CandidateSignals:
    query_terms = _query_terms(intent)
    field_tokens = {
        name: _tokens(candidate.product.get(name))
        for name in SEARCH_FIELDS
    }
    denominator = len(query_terms)
    field_coverages = {
        name: 0.0 if denominator == 0 else len(set(query_terms) & tokens) / denominator
        for name, tokens in field_tokens.items()
    }

    term_credits: list[float] = []
    matched_terms: list[str] = []
    for term in query_terms:
        credit = max(
            (float(config.field_weights.get(name, 0.0)) for name, tokens in field_tokens.items() if term in tokens),
            default=0.0,
        )
        term_credits.append(credit)
        if credit > 0:
            matched_terms.append(term)
    query_coverage = 0.0 if not term_credits else sum(term_credits) / len(term_credits)

    retrieval_rank = candidate.retrieval_rank
    if retrieval_rank is None:
        retrieval_rank = candidate.bm25_rank
    if retrieval_rank is None or retrieval_rank < 1:
        retrieval_signal = 0.0
    else:
        retrieval_signal = 1.0 / math.log2(retrieval_rank + 1)

    candidate_tokens = set().union(*field_tokens.values())
    matched_exclusions = tuple(term for term in intent.excluded_terms if term in candidate_tokens)
    budget_compatible, budget_violation = _budget_signals(
        intent.budget,
        candidate.product.get("price"),
        config,
    )
    return CandidateSignals(
        retrieval_rank_signal=retrieval_signal,
        query_coverage=query_coverage,
        field_coverages=field_coverages,
        query_terms=query_terms,
        matched_query_terms=tuple(matched_terms),
        budget_compatible=budget_compatible,
        budget_violation=budget_violation,
        negative_violation=1.0 if matched_exclusions else 0.0,
        matched_exclusions=matched_exclusions,
    )


def score_candidate(
    signals: CandidateSignals,
    config: ScoringConfig = DEFAULT_CONFIG,
) -> BaseScore:
    contributions = {
        "retrieval": signals.retrieval_rank_signal * config.retrieval_weight,
        "query_coverage": signals.query_coverage * config.query_coverage_weight,
        "budget": (
            signals.budget_compatible * config.budget_compatible_boost
            - signals.budget_violation * config.budget_violation_penalty
        ),
        "negative_violation": -signals.negative_violation * config.negative_violation_penalty,
    }
    return BaseScore(
        weighted_contributions=contributions,
        base_relevance_score=sum(contributions.values()),
    )


def score_candidates(
    intent: RerankIntent,
    candidates: list[Candidate],
    config: ScoringConfig = DEFAULT_CONFIG,
) -> list[ScoredCandidate]:
    results: list[ScoredCandidate] = []
    for candidate in candidates:
        signals = extract_signals(intent, candidate, config)
        base = score_candidate(signals, config)
        results.append(ScoredCandidate(
            candidate=candidate,
            signals=signals,
            weighted_contributions=base.weighted_contributions,
            base_relevance_score=base.base_relevance_score,
        ))
    return results


def _retrieval_tie_rank(candidate: Candidate) -> tuple[int, int]:
    missing = 10**9
    return candidate.bm25_rank or missing, candidate.dense_rank or missing


def _effective_nonnegative(value: float) -> float:
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _policy_items(
    intent: RerankIntent,
    base_order: list[ScoredCandidate],
    policy_config: PolicyConfig,
) -> tuple[list[_PolicyCandidate], float, float]:
    pool_size = min(max(policy_config.rerank_pool_size, 0), len(base_order))
    finite_scores = [
        item.base_relevance_score
        for item in base_order[:pool_size]
        if math.isfinite(item.base_relevance_score)
    ]
    score_min = min(finite_scores, default=0.0)
    score_max = max(finite_scores, default=0.0)
    score_range = score_max - score_min

    result: list[_PolicyCandidate] = []
    for base_rank, item in enumerate(base_order, start=1):
        if base_rank > pool_size or not math.isfinite(item.base_relevance_score):
            normalized = 0.0
        elif score_range == 0.0:
            normalized = 1.0
        else:
            normalized = (item.base_relevance_score - score_min) / score_range
        result.append(_PolicyCandidate(
            scored=item,
            base_rank=base_rank,
            normalized_relevance=normalized,
            constraint_quality=_constraint_quality(intent, item.candidate),
        ))
    return result, score_min, score_max


def _relevance_bands(
    items: list[_PolicyCandidate],
    threshold: float,
) -> list[list[_PolicyCandidate]]:
    effective_threshold = _effective_nonnegative(threshold)
    bands: list[list[_PolicyCandidate]] = []
    for item in items:
        if not bands or (
            bands[-1][0].normalized_relevance - item.normalized_relevance
            > effective_threshold
        ):
            bands.append([])
        bands[-1].append(item)
    return [
        [
            replace(item, band_index=index, band_size=len(band))
            for item in band
        ]
        for index, band in enumerate(bands, start=1)
    ]


def _constraint_tokens(intent: RerankIntent) -> set[str]:
    # V1 removes fixed tokens globally across similarity fields. A token can
    # have another semantic role elsewhere, so attribute-specific removal is
    # intentionally reserved for a future contract-aware refinement.
    return {
        token
        for values in intent.hard_constraints.values()
        for value in values
        for token in _tokens(value)
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return 0.0 if not union else len(left & right) / len(union)


def _product_similarity(
    left: Candidate,
    right: Candidate,
    intent: RerankIntent,
    policy_config: PolicyConfig,
) -> float:
    fixed = _constraint_tokens(intent)
    weights = {
        "title": policy_config.title_similarity_weight,
        "categories": policy_config.category_similarity_weight,
        "features": policy_config.feature_similarity_weight,
        "store": policy_config.store_similarity_weight,
    }
    positive = {
        field_name: weight
        for field_name, weight in weights.items()
        if math.isfinite(weight) and weight > 0.0
    }
    denominator = sum(positive.values())
    if denominator == 0.0:
        return 0.0
    return sum(
        weight
        * _jaccard(
            _tokens(left.product.get(field_name)) - fixed,
            _tokens(right.product.get(field_name)) - fixed,
        )
        for field_name, weight in positive.items()
    ) / denominator


def _mmr_metrics(
    item: _PolicyCandidate,
    selected: list[_PolicyCandidate],
    intent: RerankIntent,
    policy_config: PolicyConfig,
) -> tuple[float, float, float]:
    maximum_similarity = _maximum_similarity(
        item,
        selected,
        intent,
        policy_config,
    )
    relevance_weight = _effective_nonnegative(
        policy_config.browsing_relevance_weight
    )
    redundancy_weight = _effective_nonnegative(
        policy_config.browsing_redundancy_weight
    )
    penalty = redundancy_weight * maximum_similarity
    utility = relevance_weight * item.normalized_relevance - penalty
    return maximum_similarity, penalty, utility


def _maximum_similarity(
    item: _PolicyCandidate,
    selected: list[_PolicyCandidate],
    intent: RerankIntent,
    policy_config: PolicyConfig,
) -> float:
    return max(
        (
            _product_similarity(
                item.scored.candidate,
                chosen.scored.candidate,
                intent,
                policy_config,
            )
            for chosen in selected
        ),
        default=0.0,
    )


def _promotion_allowed(
    candidate_item: _PolicyCandidate,
    all_remaining: list[_PolicyCandidate],
    selected: list[_PolicyCandidate],
    output_slot: int,
    intent: RerankIntent,
    policy_config: PolicyConfig,
) -> bool:
    boundary = max(policy_config.promotion_boundary, 0)
    if output_slot > boundary or candidate_item.base_rank <= boundary:
        return True
    incumbents = [
        item
        for item in all_remaining
        if item.base_rank <= boundary
    ]
    if not incumbents:
        return False
    displaced = max(incumbents, key=lambda item: item.base_rank)
    threshold = _effective_nonnegative(policy_config.near_tie_threshold)
    if abs(
        candidate_item.normalized_relevance - displaced.normalized_relevance
    ) > threshold:
        return False
    if candidate_item.constraint_quality > displaced.constraint_quality:
        return False
    redundancy_gain = (
        _maximum_similarity(displaced, selected, intent, policy_config)
        - _maximum_similarity(candidate_item, selected, intent, policy_config)
    )
    minimum_gain = _effective_nonnegative(
        policy_config.promotion_min_redundancy_gain
    )
    return redundancy_gain >= minimum_gain


def _choose_browsing_candidate(
    remaining_in_band: list[_PolicyCandidate],
    all_remaining: list[_PolicyCandidate],
    selected: list[_PolicyCandidate],
    output_slot: int,
    intent: RerankIntent,
    policy_config: PolicyConfig,
) -> tuple[_PolicyCandidate, tuple[float, float, float]]:
    quality_levels = sorted({
        item.constraint_quality
        for item in remaining_in_band
    })
    for quality in quality_levels:
        partition = [
            item
            for item in remaining_in_band
            if item.constraint_quality == quality
        ]
        metrics = {
            item.base_rank: _mmr_metrics(
                item,
                selected,
                intent,
                policy_config,
            )
            for item in partition
        }
        candidates_by_utility = sorted(
            partition,
            key=lambda item: (
                -metrics[item.base_rank][2],
                item.base_rank,
                item.scored.candidate.parent_asin,
            ),
        )
        for item in candidates_by_utility:
            if _promotion_allowed(
                item,
                all_remaining,
                selected,
                output_slot,
                intent,
                policy_config,
            ):
                return item, metrics[item.base_rank]

    boundary = max(policy_config.promotion_boundary, 0)
    incumbents = [
        item
        for item in remaining_in_band
        if item.base_rank <= boundary
    ]
    fallback = min(
        incumbents or remaining_in_band,
        key=lambda item: (
            item.base_rank,
            item.scored.candidate.parent_asin,
        ),
    )
    return fallback, _mmr_metrics(
        fallback,
        selected,
        intent,
        policy_config,
    )


def _select_browsing(
    intent: RerankIntent,
    items: list[_PolicyCandidate],
    policy_config: PolicyConfig,
) -> tuple[list[_PolicyCandidate], dict[int, dict[str, float]], int]:
    pool_size = min(max(policy_config.rerank_pool_size, 0), len(items))
    pool, tail = items[:pool_size], items[pool_size:]
    protected_count = min(max(policy_config.protected_prefix, 0), len(pool))
    protected = list(pool[:protected_count])
    bands = _relevance_bands(
        pool[protected_count:],
        policy_config.near_tie_threshold,
    )
    selected = list(protected)
    ordered = list(protected)
    diagnostics: dict[int, dict[str, float]] = {}
    all_remaining = [item for band in bands for item in band]

    for band in bands:
        remaining = list(band)
        while remaining:
            output_slot = len(ordered) + 1
            chosen, chosen_metrics = _choose_browsing_candidate(
                remaining,
                all_remaining,
                selected,
                output_slot,
                intent,
                policy_config,
            )
            maximum_similarity, penalty, utility = chosen_metrics
            diagnostics[chosen.base_rank] = {
                "maximum_similarity": maximum_similarity,
                "redundancy_penalty": penalty,
                "selection_utility": utility,
            }
            remaining.remove(chosen)
            all_remaining.remove(chosen)
            selected.append(chosen)
            ordered.append(chosen)

    return ordered + tail, diagnostics, len(bands)


def _ranked_results(
    ordered: list[_PolicyCandidate],
    selection_metrics: Mapping[int, Mapping[str, float]],
    score_min: float,
    score_max: float,
    band_count: int,
    pool_size: int,
) -> list[RankedCandidate]:
    swap_count = sum(
        final_rank != item.base_rank
        for final_rank, item in enumerate(ordered[:pool_size], start=1)
    )
    results: list[RankedCandidate] = []
    for final_rank, item in enumerate(ordered, start=1):
        selected = selection_metrics.get(item.base_rank, {})
        adjustments = {
            "max_similarity_when_selected": selected.get("maximum_similarity", 0.0),
            "redundancy_penalty_when_selected": selected.get("redundancy_penalty", 0.0),
            "mmr_selection_utility": selected.get("selection_utility", 0.0),
            "selected_at_step": float(final_rank),
            "hard_constraint_violations": float(item.constraint_quality[0]),
            "hard_constraint_unknowns": float(item.constraint_quality[1]),
            "normalized_relevance": item.normalized_relevance,
            "normalized_score_min": score_min,
            "normalized_score_max": score_max,
            "normalized_score_range": score_max - score_min,
            "policy_band_index": float(item.band_index),
            "policy_band_size": float(item.band_size),
            "policy_band_count": float(band_count),
            "policy_swap_count": float(swap_count),
        }
        scored_item = item.scored
        results.append(RankedCandidate(
            candidate=scored_item.candidate,
            signals=scored_item.signals,
            weighted_contributions=scored_item.weighted_contributions,
            base_relevance_score=scored_item.base_relevance_score,
            base_score_rank=item.base_rank,
            policy_adjustments=adjustments,
            final_score=scored_item.base_relevance_score,
            final_rank=final_rank,
        ))
    return results


def rerank(
    intent: RerankIntent,
    scored_candidates: list[ScoredCandidate],
    config: ScoringConfig = DEFAULT_CONFIG,
    policy_config: PolicyConfig = DEFAULT_POLICY_CONFIG,
) -> list[RankedCandidate]:
    del config
    base_order = sorted(
        scored_candidates,
        key=lambda item: (
            -item.base_relevance_score,
            *_retrieval_tie_rank(item.candidate),
            item.candidate.parent_asin,
        ),
    )
    mode = (
        intent.intent_mode
        if intent.intent_mode in {"buying", "browsing", "uncertain"}
        else "uncertain"
    )
    items, score_min, score_max = _policy_items(intent, base_order, policy_config)
    pool_size = min(max(policy_config.rerank_pool_size, 0), len(items))
    pool, tail = items[:pool_size], items[pool_size:]

    selection_metrics: Mapping[int, Mapping[str, float]] = {}
    if mode == "buying":
        bands = _relevance_bands(pool, policy_config.near_tie_threshold)
        ordered = [
            item
            for band in bands
            for item in sorted(
                band,
                key=lambda value: (
                    value.constraint_quality,
                    value.base_rank,
                    value.scored.candidate.parent_asin,
                ),
            )
        ] + tail
        band_count = len(bands)
    elif mode == "browsing":
        ordered, selection_metrics, band_count = _select_browsing(
            intent,
            items,
            policy_config,
        )
    else:
        ordered = items
        band_count = 0

    return _ranked_results(
        ordered,
        selection_metrics=selection_metrics,
        score_min=score_min,
        score_max=score_max,
        band_count=band_count,
        pool_size=pool_size,
    )


def rank_candidates(
    intent: RerankIntent,
    candidates: list[Candidate],
    config: ScoringConfig = DEFAULT_CONFIG,
    policy_config: PolicyConfig = DEFAULT_POLICY_CONFIG,
) -> list[RankedCandidate]:
    return rerank(
        intent,
        score_candidates(intent, candidates, config),
        config,
        policy_config,
    )
