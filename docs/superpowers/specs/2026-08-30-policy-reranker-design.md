# Policy Reranker Design

## Purpose

Extend the existing pointwise product scorer with a listwise policy reranker. The scorer continues to estimate how relevant each candidate is in isolation. The policy reranker may then reorder near-tied candidates when the runtime intent warrants it, while protecting relevance and reliable hard constraints.

The implementation is owned by Person 3 and is confined to:

- `starter/reranker.py`
- `tests/test_reranker.py`

It must not modify or depend on Person 1 parsing logic, Person 2 retrieval logic, shared contracts, the evaluator, or datasets.

## Runtime Modes

The only production runtime modes are:

- `buying`: preserve base relevance order, except that a reliable hard-constraint guard may resolve near ties.
- `browsing`: apply protected, banded Maximal Marginal Relevance (MMR), subject to the same guard.
- `uncertain`: preserve base relevance order without diversity.

Any unknown mode is normalized to `uncertain`. `boundary` is an evaluator scenario label, not a production runtime mode, and must never appear in policy logic.

## Inputs and Compatibility

The reranker consumes only normalized `RerankIntent`, `ScoredCandidate` objects, `ScoringConfig`, and a new `PolicyConfig`. The normalized intent field is named `hard_constraints`; Person 3 must not create an alias or adapter under another name. The conflicting field in the current local dataclass must be renamed to the agreed `hard_constraints` name when this policy is implemented. The reranker does not parse conversation text to discover hard constraints. Temporary `intent_from_message` behavior remains an adapter for existing tests and is not a dependency of policy scoring.

`PolicyConfig` is a separate frozen dataclass with these V1 defaults:

| Setting | Default |
|---|---:|
| `browsing_relevance_weight` | `0.90` |
| `browsing_redundancy_weight` | `0.10` |
| `protected_prefix` | `3` |
| `rerank_pool_size` | `20` |
| `near_tie_threshold` | `0.05` |
| `promotion_boundary` | `10` |
| `promotion_min_redundancy_gain` | `0.10` |
| `title_similarity_weight` | `0.40` |
| `category_similarity_weight` | `0.30` |
| `feature_similarity_weight` | `0.20` |
| `store_similarity_weight` | `0.10` |

`rerank` and `rank_candidates` accept an optional `PolicyConfig`, preserving all existing call sites.

`RankedCandidate.final_score` stays in place because it is part of an existing shared data shape. It is always set to `base_relevance_score`, is never used to sort the policy result, and is explicitly non-authoritative. `final_rank` is the authoritative output.

## Reliable Hard-Constraint Guard

Only normalized entries in `RerankIntent.hard_constraints`, shaped as `Mapping[str, Sequence[str]]`, are authoritative hard constraints in V1. Query text, `positive_terms`, and values inferred by the temporary parser do not become hard constraints. This convention lets Person 1 supply reliable structured state without creating a parser dependency in Person 3 code.

Each hard-constraint key maps to one or more acceptable normalized values. Values within one key use OR semantics, while different keys use AND semantics:

```text
{"color": ["black", "navy"], "feature": ["waterproof"]}
= (color is black OR navy) AND (feature is waterproof)
```

This V1 mapping cannot express two independently mandatory values for the same key. Person 1 must not encode `feature=["waterproof", "insulated"]` when both are required, because Person 3 will interpret that list as OR. Extending the shared constraint representation for repeated cumulative clauses is outside this implementation's scope.

### Deferred V2 contract extension

V2 should support multiple cumulative clauses for the same attribute. Clauses would combine with AND, while acceptable values inside one clause would retain OR semantics:

```json
[
  {"attribute": "feature", "acceptable_values": ["waterproof"]},
  {"attribute": "feature", "acceptable_values": ["insulated"]}
]
```

This extension requires coordination with Person 1 and is deliberately excluded from V1. Until that contract exists, Person 1 must treat every value list in `hard_constraints` as alternatives rather than independently mandatory values.

Constraint evaluation is isolated behind:

```python
evaluate_hard_constraint(
    constraint_key: str,
    acceptable_values: Sequence[str],
    candidate: Candidate,
) -> ConstraintState
```

`ConstraintState` has three internal outcomes:

- `SATISFIED`: attribute-aware candidate metadata matches at least one acceptable value.
- `UNKNOWN`: the candidate lacks reliable metadata for the attribute and no fallback text proves a match.
- `VIOLATED`: reliable attribute-specific metadata is present and contradicts every acceptable value.

Evaluation precedence is deterministic: when primary evidence exists, a matching acceptable value is `SATISFIED` and no match is `VIOLATED`; fallback evidence is ignored. When primary evidence is absent, a fallback match is `SATISFIED` and no fallback match is `UNKNOWN`.

Missing information is never a violation. Attribute-aware primary evidence determines whether a contradiction is reliable; fallback text may prove satisfaction but its absence cannot prove violation. V1 routes evidence as follows:

| Constraint key | Primary evidence capable of contradiction | Fallback evidence capable only of satisfaction |
|---|---|---|
| `brand` | `store`; brand/manufacturer entries in `details` | `title` |
| `color` | color entries in `details` | `title`, `features` |
| `material` | material/fabric entries in `details` | `features`, `title` |
| `category` | `categories` | `title` |
| `size` | size entries in `details` | `title`, `features` |
| `feature` | matching feature entries in `details` | `features`, `description` |
| `use_case` | use-case/activity entries in `details` | `categories`, `title`, `features`, `description` |
| unknown key | a same-name entry in `details` | `title`, `categories`, `features`, `description`, `store` |

Matching is performed within one routed field at a time, so tokens from unrelated fields cannot combine into false matches such as color `black` plus description `diamond pattern` satisfying brand `Black Diamond`. All tokens of one acceptable value must be present in the same routed field value.

A value occurrence preceded immediately by `not`, `no`, or `without`, or prefixed with `non-`, is not positive match evidence unless that marker is itself part of the normalized acceptable value. Examples such as `not waterproof`, `without leather`, and `non-waterproof` therefore cannot prove satisfaction for `waterproof` or `leather`. This conservative local check is applied to both primary and fallback fields. In primary evidence, an explicit non-match can still lead to `VIOLATED`; in fallback evidence, a negated occurrence is merely ignored, leaving the result `UNKNOWN` when no other positive match exists. V1 does not attempt general semantic negation analysis.

Each candidate receives a constraint-quality tuple of `(violated_count, unknown_count)`, ordered ascending. This produces `satisfied > unknown > violated` without turning absent metadata into a strong negative decision.

The guard compares constraint-quality tuples rather than filtering products from the result:

- Diversity must never promote a candidate with worse constraint quality over a comparable candidate with better constraint quality.
- Buying mode forms the same near-tie relevance bands used by browsing, orders candidates by constraint quality only within each band, and retains stable base relevance order within the same quality partition. It never moves candidates across relevance bands.
- Browsing mode partitions each relevance band by constraint quality before applying MMR, so MMR cannot cross a constraint-quality partition.
- Uncertain mode remains pure relevance order in V1.

Budget and exclusions remain pointwise scorer signals until their source can be explicitly guaranteed as reliable structured state. The policy layer must not guess source reliability.

## Browsing Policy

### Base ordering and normalization

Candidates first receive the existing deterministic base order: descending `base_relevance_score`, then retrieval tie ranks, then `parent_asin`.

For the reranking pool only, finite base relevance is min-max normalized to `[0, 1]`. A non-finite score normalizes to `0.0`. If every finite score is equal, every finite normalized relevance value is `1.0`. Candidates after `rerank_pool_size` retain their base order.

### Protected prefix and relevance bands

The first `protected_prefix` candidates are copied unchanged into the final list and participate in later redundancy calculations.

The remainder of the reranking pool is divided greedily in base order. A band begins with its highest-relevance candidate and includes following candidates while the difference between the band leader's normalized relevance and their normalized relevance is at most `near_tie_threshold`. Candidates never move across bands.

Within each band, candidates are first partitioned by `(violated_count, unknown_count)`. Better-quality partitions are selected before worse-quality partitions. MMR operates only within one such partition at a time.

### Constraint-aware metadata similarity

Similarity is a configurable weighted sum of Jaccard similarities over product metadata. With the V1 defaults:

```text
similarity(a, b) =
    0.40 * title_jaccard
  + 0.30 * category_jaccard
  + 0.20 * feature_jaccard
  + 0.10 * store_jaccard
```

Before similarity is calculated, tokens belonging to authoritative hard-constraint values are removed from both products' field representations. No other query tokens are removed. This prevents fixed constraints from masquerading as undesirable redundancy while retaining meaningful variation from soft and non-fixed terms.

Empty-versus-empty field sets have Jaccard similarity `0.0`. Configured similarity weights are normalized by their positive sum, allowing a field such as store to be disabled with weight `0.0`. If every weight is non-positive, total product similarity is `0.0`.

### Greedy MMR selection

For each candidate under consideration:

```text
max_similarity = max(similarity(candidate, selected_item) for selected_item in Selected)
mmr_utility = 0.90 * normalized_relevance - 0.10 * max_similarity
```

`Selected` is defined exactly as:

1. the protected prefix,
2. products selected from all earlier bands, and
3. products already selected from the current band.

The candidate with greatest MMR utility is selected next. Ties retain base order and then use `parent_asin` for determinism.

### Selection-time promotion guard

A product whose base rank is numerically greater than `promotion_boundary` may enter the protected output region only when all three conditions hold against the base-region product it would displace. The competition default of `10` makes that region the top 10:

1. their normalized relevance difference is no greater than `near_tie_threshold`,
2. the promoted product has equal or better constraint quality, and
3. the following redundancy gain is at least `promotion_min_redundancy_gain`:

```text
boundary_context = all candidates finalized before the current output slot
displaced_candidate = the unselected base-region candidate with the greatest base rank
promoted_redundancy = max_similarity(promoted_candidate, boundary_context)
displaced_redundancy = max_similarity(displaced_candidate, boundary_context)
redundancy_gain = displaced_redundancy - promoted_redundancy
```

The same `boundary_context` is used for both candidates. If it is empty, both redundancies and the gain are `0.0`.

The guard is enforced during greedy selection, before an outsider is placed into a protected-region slot:

1. Calculate MMR utilities for the remaining candidates in the active relevance band and constraint-quality partition.
2. If the greatest-utility candidate originated outside the protected output region, evaluate it against the current `displaced_candidate` using the three promotion conditions.
3. If it passes, select it normally.
4. If it fails, mark it ineligible for this output slot and evaluate the next-greatest-utility candidate. It remains eligible for later slots and its utility is recomputed against the actual `Selected` set then.
5. If every remaining candidate in the active quality partition is ineligible for the protected slot, consider the next constraint-quality partition in the same relevance band. This is the only case where the promotion guard overrides quality-partition order.

No post-hoc reversion occurs. Consequently, every later MMR utility is calculated from the sequence that actually survives into the final ranking.

## Diagnostics

Because greedy MMR produces a selection sequence rather than a globally comparable score, the reranker does not invent a new universal final score. Each `RankedCandidate.policy_adjustments` mapping contains numeric diagnostics:

- `max_similarity_when_selected`
- `redundancy_penalty_when_selected`
- `mmr_selection_utility`
- `selected_at_step`
- `hard_constraint_violations`
- `hard_constraint_unknowns`
- `normalized_relevance`
- `normalized_score_min`
- `normalized_score_max`
- `normalized_score_range`
- `policy_band_index`
- `policy_band_size`
- `policy_band_count`
- `policy_swap_count`

For relevance-only candidates, selection diagnostics are neutral and `selected_at_step` follows base order. `policy_swap_count` is the number of candidates in the reranking pool whose final rank differs from their base rank. Pool-level diagnostics such as normalized score range, total band count, band sizes through each candidate's `policy_band_size`, and swap count are repeated on each result because the existing shared result shape has no separate list-diagnostics object.

## Error Handling and Determinism

- Invalid policy modes fall back to `uncertain`.
- Negative counts and thresholds are clamped to zero for use.
- Non-finite policy weights behave as zero.
- Missing or malformed product metadata produces empty token sets rather than an exception.
- The input candidates and product metadata are never mutated.
- Every policy tie has an explicit base-rank and `parent_asin` fallback.
- The reranker always returns the complete candidate pool with continuous one-based final ranks.

## Testing Strategy

Tests in `tests/test_reranker.py` will cover:

- uncertain exact relevance preservation;
- buying relevance-band preservation, within-band constraint-quality promotion, and absence of MMR;
- rejection of a runtime `boundary` special case;
- protected-prefix stability;
- no movement across relevance bands;
- diversity promotion within a near-tied browsing band;
- protected and earlier selections contributing to redundancy;
- constraint-aware similarity removing only authoritative fixed values;
- hard-constraint guards preventing diversity from promoting worse constraint quality;
- missing attribute metadata producing `UNKNOWN` rather than `VIOLATED`;
- attribute-aware matching preventing cross-field false positives;
- OR semantics within a hard-constraint value list and AND semantics across keys;
- no hard guard arising from the temporary message parser;
- selection-time promotion-guard acceptance, deferral, and recomputation paths;
- negated fallback values not proving constraint satisfaction;
- deterministic ties, complete-pool output, non-mutation, and policy diagnostics;
- configuration changes affecting each heuristic;
- preservation of existing budget and pointwise scorer tests.

After focused unit tests pass, run the full test suite and local evaluator. Acceptance criteria are:

- buying scenario metrics do not regress;
- browsing HR@10 does not regress, browsing MRR should improve where possible, and helpful promotions are at least as frequent as harmful promotions;
- overall recommended technical score does not regress;
- conclusions are based on aggregate scenario results, not one or two public examples.
