from __future__ import annotations

import copy
import inspect
import math
import unittest

import starter.reranker as reranker_module
from starter.reranker import (
    BaseScore,
    BudgetConstraint,
    Candidate,
    CandidateSignals,
    PolicyConfig,
    RerankIntent,
    ScoredCandidate,
    ScoringConfig,
    extract_signals,
    intent_from_message,
    rank_candidates,
    rerank,
    score_candidate,
    score_candidates,
)


def product(**overrides: object) -> dict:
    value = {
        "title": "",
        "categories": [],
        "features": [],
        "details": {},
        "description": [],
        "price": None,
        "store": None,
        "average_rating": 4.0,
        "rating_number": 10,
    }
    value.update(overrides)
    return value


def candidate(parent_asin: str = "A", rank: int = 1, **metadata: object) -> Candidate:
    return Candidate(
        parent_asin=parent_asin,
        product=product(**metadata),
        bm25_rank=rank,
        bm25_score=-10.0,
    )


def scored(
    parent_asin: str,
    score: float,
    rank: int,
    **metadata: object,
) -> ScoredCandidate:
    item = candidate(parent_asin, rank, **metadata)
    signals = CandidateSignals(
        retrieval_rank_signal=0.0,
        query_coverage=0.0,
        field_coverages={},
        query_terms=(),
        matched_query_terms=(),
        budget_compatible=0.0,
        budget_violation=0.0,
        negative_violation=0.0,
        matched_exclusions=(),
    )
    return ScoredCandidate(
        candidate=item,
        signals=signals,
        weighted_contributions={},
        base_relevance_score=score,
    )


class SignalExtractionTest(unittest.TestCase):
    def normalized_budget_signals(
        self,
        budget: BudgetConstraint,
        price: object,
        config: ScoringConfig,
    ) -> tuple[float, float]:
        signals = extract_signals(
            RerankIntent(query="", budget=budget),
            candidate(price=price),
            config,
        )
        return signals.budget_compatible, signals.budget_violation

    def test_query_coverage_rewards_terms_covered_across_fields(self) -> None:
        config = ScoringConfig(field_weights={
            "title": 1.0,
            "categories": 0.9,
            "features": 0.5,
            "details": 0.4,
            "description": 0.2,
            "store": 0.1,
        })
        intent = RerankIntent(query="black waterproof hiking shoes")
        item = candidate(
            title="Black hiking shoes",
            features=["Waterproof membrane"],
        )

        signals = extract_signals(intent, item, config)

        self.assertAlmostEqual(signals.query_coverage, 0.875)
        self.assertEqual(signals.matched_query_terms, ("black", "waterproof", "hiking", "shoes"))
        self.assertEqual(signals.field_coverages["title"], 0.75)
        self.assertEqual(signals.field_coverages["features"], 0.25)

    def test_field_weight_configuration_changes_query_coverage(self) -> None:
        intent = RerankIntent(query="columbia")
        item = candidate(title="Columbia jacket")
        high_title = ScoringConfig(field_weights={"title": 1.0})
        low_title = ScoringConfig(field_weights={"title": 0.2})

        high = extract_signals(intent, item, high_title)
        low = extract_signals(intent, item, low_title)

        self.assertEqual(high.query_coverage, 1.0)
        self.assertEqual(low.query_coverage, 0.2)

    def test_missing_price_is_neutral(self) -> None:
        intent = intent_from_message("I need shoes under $100")

        signals = extract_signals(intent, candidate(price=None), ScoringConfig())

        self.assertEqual(signals.budget_compatible, 0.0)
        self.assertEqual(signals.budget_violation, 0.0)
        self.assertEqual(score_candidate(signals, ScoringConfig()).weighted_contributions["budget"], 0.0)

    def test_known_budget_compatibility_is_positive(self) -> None:
        config = ScoringConfig(budget_compatible_boost=0.2)
        intent = intent_from_message("I need shoes under $100")

        signals = extract_signals(intent, candidate(price=80.0), config)
        score = score_candidate(signals, config)

        self.assertEqual(signals.budget_compatible, 1.0)
        self.assertEqual(signals.budget_violation, 0.0)
        self.assertEqual(score.weighted_contributions["budget"], 0.2)

    def test_known_budget_violation_is_negative(self) -> None:
        config = ScoringConfig(budget_violation_penalty=0.3)
        intent = intent_from_message("I need shoes under $100")

        signals = extract_signals(intent, candidate(price=180.0), config)
        score = score_candidate(signals, config)

        self.assertEqual(signals.budget_compatible, 0.0)
        self.assertEqual(signals.budget_violation, 1.0)
        self.assertEqual(score.weighted_contributions["budget"], -0.3)

    def test_around_budget_signal_strengths_follow_tiered_curve(self) -> None:
        config = ScoringConfig()
        cases = [
            (BudgetConstraint("around", 500.0), 500.0, (1.0, 0.0)),
            (BudgetConstraint("around", 500.0), 587.5, (0.5, 0.0)),
            (BudgetConstraint("around", 500.0), 675.0, (0.0, 0.0)),
            (BudgetConstraint("around", 500.0), 762.5, (0.0, 0.5)),
            (BudgetConstraint("around", 500.0), 850.0, (0.0, 1.0)),
            (BudgetConstraint("around", 5_000.0), 5_625.0, (0.5, 0.0)),
            (BudgetConstraint("around", 5_000.0), 6_250.0, (0.0, 0.0)),
            (BudgetConstraint("around", 5_000.0), 6_875.0, (0.0, 0.5)),
            (BudgetConstraint("around", 5_000.0), 7_500.0, (0.0, 1.0)),
            (BudgetConstraint("around", 20_000.0), 21_500.0, (0.5, 0.0)),
            (BudgetConstraint("around", 20_000.0), 23_000.0, (0.0, 0.0)),
            (BudgetConstraint("around", 20_000.0), 24_500.0, (0.0, 0.5)),
            (BudgetConstraint("around", 20_000.0), 26_000.0, (0.0, 1.0)),
        ]

        for budget, price, expected in cases:
            with self.subTest(target=budget.value, price=price):
                compatible, violation = self.normalized_budget_signals(budget, price, config)
                self.assertAlmostEqual(compatible, expected[0])
                self.assertAlmostEqual(violation, expected[1])

    def test_around_budget_tiers_use_the_normalized_target_value(self) -> None:
        config = ScoringConfig()
        boundary_cases = [
            (999.99, 1_349.9865),
            (1_000.0, 1_250.0),
            (9_999.99, 12_499.9875),
            (10_000.0, 11_500.0),
        ]

        for target, price in boundary_cases:
            with self.subTest(target=target):
                compatible, violation = self.normalized_budget_signals(
                    BudgetConstraint("around", target),
                    price,
                    config,
                )
                self.assertAlmostEqual(compatible, 0.0)
                self.assertAlmostEqual(violation, 0.0)

    def test_around_budget_scoring_is_symmetric_and_caps_penalties(self) -> None:
        config = ScoringConfig()
        budget = BudgetConstraint("around", 500.0)

        self.assertEqual(self.normalized_budget_signals(budget, 325.0, config), (0.0, 0.0))
        self.assertEqual(self.normalized_budget_signals(budget, 675.0, config), (0.0, 0.0))
        self.assertEqual(self.normalized_budget_signals(budget, 100.0, config), (0.0, 1.0))
        self.assertEqual(self.normalized_budget_signals(budget, 900.0, config), (0.0, 1.0))

    def test_budget_signals_keep_invalid_values_neutral_and_zero_price_valid(self) -> None:
        config = ScoringConfig()
        budget = BudgetConstraint("around", 500.0)

        for price in (None, "—", -1.0):
            with self.subTest(price=price):
                self.assertEqual(
                    self.normalized_budget_signals(budget, price, config),
                    (0.0, 0.0),
                )
        self.assertEqual(
            self.normalized_budget_signals(BudgetConstraint("around", 0.0), 0.0, config),
            (0.0, 0.0),
        )
        self.assertEqual(self.normalized_budget_signals(budget, 0.0, config), (0.0, 1.0))

    def test_maximum_budget_signal_behavior_is_unchanged(self) -> None:
        config = ScoringConfig()
        budget = BudgetConstraint("maximum", 100.0)

        self.assertEqual(self.normalized_budget_signals(budget, 80.0, config), (1.0, 0.0))
        self.assertEqual(self.normalized_budget_signals(budget, 180.0, config), (0.0, 1.0))

    def test_nonpositive_and_nonfinite_budget_targets_are_neutral(self) -> None:
        config = ScoringConfig()

        for kind in ("around", "maximum"):
            for target in (-1.0, float("-inf"), float("inf"), float("nan")):
                with self.subTest(kind=kind, target=target):
                    self.assertEqual(
                        self.normalized_budget_signals(
                            BudgetConstraint(kind, target),
                            100.0,
                            config,
                        ),
                        (0.0, 0.0),
                    )

    def test_explicit_legacy_tolerances_preserve_bucket_behavior(self) -> None:
        try:
            config = ScoringConfig(
                around_budget_match_tolerance=0.20,
                around_budget_violation_tolerance=0.50,
            )
        except TypeError as error:
            self.fail(f"legacy ScoringConfig keywords must remain accepted: {error}")
        budget = BudgetConstraint("around", 100.0)

        self.assertEqual(self.normalized_budget_signals(budget, 110.0, config), (1.0, 0.0))
        self.assertEqual(self.normalized_budget_signals(budget, 130.0, config), (0.0, 0.0))
        self.assertEqual(self.normalized_budget_signals(budget, 160.0, config), (0.0, 1.0))

    def test_negative_constraint_parser_is_conservative(self) -> None:
        self.assertEqual(intent_from_message("Those options are not quite right yet").excluded_terms, ())
        self.assertEqual(intent_from_message("I don't have a preference for color").excluded_terms, ())
        self.assertEqual(intent_from_message("Ignore my earlier preference").excluded_terms, ())
        self.assertEqual(intent_from_message("Avoid Nike").excluded_terms, ("nike",))
        self.assertEqual(intent_from_message("Anything except black").excluded_terms, ("black",))

    def test_negative_match_is_a_signal_not_a_filter(self) -> None:
        config = ScoringConfig(negative_violation_penalty=0.25)
        intent = intent_from_message("Avoid Nike running shoes")
        nike = candidate("NIKE", 1, title="Nike running shoes", store="Nike")
        other = candidate("OTHER", 2, title="Other running shoes")

        ranked = rank_candidates(intent, [nike, other], config)

        self.assertEqual(len(ranked), 2)
        nike_result = next(item for item in ranked if item.candidate.parent_asin == "NIKE")
        self.assertEqual(nike_result.signals.negative_violation, 1.0)
        self.assertEqual(nike_result.weighted_contributions["negative_violation"], -0.25)

    def test_query_coverage_ignores_evaluator_conversation_boilerplate(self) -> None:
        override = intent_from_message(
            "Actually, ignore my earlier preference. What I need is: Water Resistant."
        )
        generic = intent_from_message(
            "Those options are not quite right yet. Ask me about one specific attribute."
        )

        override_signals = extract_signals(
            override,
            candidate(title="Water resistant watch"),
            ScoringConfig(),
        )
        generic_signals = extract_signals(generic, candidate(), ScoringConfig())

        self.assertEqual(override_signals.query_terms, ("water", "resistant"))
        self.assertEqual(generic_signals.query_terms, ())

    def test_retrieval_signal_prefers_fused_retrieval_rank(self) -> None:
        item = Candidate(
            parent_asin="A",
            product=product(),
            retrieval_rank=4,
            bm25_rank=40,
        )

        signals = extract_signals(RerankIntent(query="shoe"), item, ScoringConfig())

        self.assertAlmostEqual(signals.retrieval_rank_signal, 1.0 / math.log2(5))

    def test_retrieval_signal_falls_back_to_bm25_rank(self) -> None:
        item = Candidate(parent_asin="A", product=product(), bm25_rank=4)

        signals = extract_signals(RerankIntent(query="shoe"), item, ScoringConfig())

        self.assertAlmostEqual(signals.retrieval_rank_signal, 1.0 / math.log2(5))

    def test_retrieval_signal_is_zero_when_all_retrieval_ranks_are_missing(self) -> None:
        item = Candidate(parent_asin="A", product=product())

        signals = extract_signals(RerankIntent(query="shoe"), item, ScoringConfig())

        self.assertEqual(signals.retrieval_rank_signal, 0.0)


class BaseScorerTest(unittest.TestCase):
    def test_scoring_configuration_controls_every_contribution(self) -> None:
        signals = CandidateSignals(
            retrieval_rank_signal=0.5,
            query_coverage=0.25,
            field_coverages={},
            query_terms=("shoe",),
            matched_query_terms=("shoe",),
            budget_compatible=1.0,
            budget_violation=0.0,
            negative_violation=1.0,
            matched_exclusions=("leather",),
        )
        config = ScoringConfig(
            retrieval_weight=0.7,
            query_coverage_weight=0.4,
            budget_compatible_boost=0.2,
            budget_violation_penalty=0.3,
            negative_violation_penalty=0.5,
        )

        result = score_candidate(signals, config)

        self.assertIsInstance(result, BaseScore)
        self.assertEqual(result.weighted_contributions, {
            "retrieval": 0.35,
            "query_coverage": 0.1,
            "budget": 0.2,
            "negative_violation": -0.5,
        })
        self.assertAlmostEqual(result.base_relevance_score, 0.15)


class HardConstraintTest(unittest.TestCase):
    def test_tri_state_evaluator_contract_exists(self) -> None:
        self.assertTrue(hasattr(reranker_module, "ConstraintState"))
        self.assertTrue(hasattr(reranker_module, "evaluate_hard_constraint"))

    def test_primary_attribute_evidence_has_three_states(self) -> None:
        accepted = ("black", "navy")

        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "color",
                accepted,
                candidate(details={"Color": "Navy"}),
            ),
            reranker_module.ConstraintState.SATISFIED,
        )
        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "color",
                accepted,
                candidate(details={}),
            ),
            reranker_module.ConstraintState.UNKNOWN,
        )
        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "color",
                accepted,
                candidate(details={"Color": "Red"}),
            ),
            reranker_module.ConstraintState.VIOLATED,
        )

    def test_values_inside_one_constraint_are_or_alternatives(self) -> None:
        result = reranker_module.evaluate_hard_constraint(
            "color",
            ("black", "navy"),
            candidate(details={"Color": "Black"}),
        )

        self.assertEqual(result, reranker_module.ConstraintState.SATISFIED)

    def test_separate_constraint_keys_are_cumulative(self) -> None:
        self.assertTrue(hasattr(reranker_module, "_constraint_quality"))
        intent = RerankIntent(
            query="",
            hard_constraints={
                "color": ["black", "navy"],
                "material": ["leather"],
            },
        )
        item = candidate(details={"Color": "Black", "Material": "Polyester"})

        self.assertEqual(reranker_module._constraint_quality(intent, item), (1, 0))

    def test_attribute_matching_does_not_combine_unrelated_fields(self) -> None:
        item = candidate(
            title="Black climbing harness",
            description=["Diamond pattern"],
        )

        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "brand",
                ("black diamond",),
                item,
            ),
            reranker_module.ConstraintState.UNKNOWN,
        )

    def test_negated_fallback_does_not_prove_satisfaction(self) -> None:
        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "feature",
                ("waterproof",),
                candidate(features=["These shoes are not waterproof"]),
            ),
            reranker_module.ConstraintState.UNKNOWN,
        )
        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "material",
                ("leather",),
                candidate(features=["Contains no leather"]),
            ),
            reranker_module.ConstraintState.UNKNOWN,
        )

    def test_primary_negation_is_a_reliable_non_match(self) -> None:
        self.assertEqual(
            reranker_module.evaluate_hard_constraint(
                "material",
                ("leather",),
                candidate(details={"Material": "No leather"}),
            ),
            reranker_module.ConstraintState.VIOLATED,
        )


class PolicyRerankerTest(unittest.TestCase):
    def test_normalized_intent_uses_hard_constraints_only(self) -> None:
        parameters = inspect.signature(RerankIntent).parameters

        self.assertIn("hard_constraints", parameters)
        self.assertNotIn("requirements", parameters)

    def test_policy_defaults_are_conservative_and_configurable(self) -> None:
        self.assertTrue(hasattr(reranker_module, "PolicyConfig"))
        config = reranker_module.PolicyConfig()

        self.assertEqual(config.browsing_relevance_weight, 0.90)
        self.assertEqual(config.browsing_redundancy_weight, 0.10)
        self.assertEqual(config.protected_prefix, 3)
        self.assertEqual(config.rerank_pool_size, 20)
        self.assertEqual(config.near_tie_threshold, 0.05)
        self.assertEqual(config.promotion_boundary, 10)
        self.assertEqual(config.promotion_min_redundancy_gain, 0.10)
        self.assertEqual(
            (
                config.title_similarity_weight,
                config.category_similarity_weight,
                config.feature_similarity_weight,
                config.store_similarity_weight,
            ),
            (0.40, 0.30, 0.20, 0.10),
        )

    def test_large_outlier_compresses_remaining_scores_into_one_near_tie_band(self) -> None:
        self.assertTrue(hasattr(reranker_module, "_policy_items"))
        self.assertTrue(hasattr(reranker_module, "_relevance_bands"))
        base_order = [
            scored("OUTLIER", 10.0, 1),
            scored("A", 1.02, 2),
            scored("B", 1.01, 3),
            scored("C", 1.00, 4),
        ]

        items, score_min, score_max = reranker_module._policy_items(
            RerankIntent(query=""),
            base_order,
            PolicyConfig(),
        )
        bands = reranker_module._relevance_bands(items, 0.05)

        self.assertEqual((score_min, score_max), (1.0, 10.0))
        self.assertEqual([len(band) for band in bands], [1, 3])
        self.assertAlmostEqual(items[1].normalized_relevance, 0.02 / 9.0)

    def test_compressed_scores_expand_into_separate_normalized_bands(self) -> None:
        self.assertTrue(hasattr(reranker_module, "_policy_items"))
        self.assertTrue(hasattr(reranker_module, "_relevance_bands"))
        base_order = [
            scored("A", 1.000003, 1),
            scored("B", 1.000002, 2),
            scored("C", 1.000001, 3),
            scored("D", 1.000000, 4),
        ]

        items, _, _ = reranker_module._policy_items(
            RerankIntent(query=""),
            base_order,
            PolicyConfig(),
        )
        bands = reranker_module._relevance_bands(items, 0.05)

        self.assertEqual([len(band) for band in bands], [1, 1, 1, 1])
        self.assertAlmostEqual(items[1].normalized_relevance, 2.0 / 3.0)

    def test_uncertain_and_boundary_preserve_exact_base_order(self) -> None:
        items = [
            scored("A", 1.00, 1),
            scored("B", 0.99, 2),
            scored("C", 0.50, 3),
        ]

        uncertain = rerank(RerankIntent(query="", intent_mode="uncertain"), items)
        boundary = rerank(RerankIntent(query="", intent_mode="boundary"), items)

        self.assertEqual([item.candidate.parent_asin for item in uncertain], ["A", "B", "C"])
        self.assertEqual([item.candidate.parent_asin for item in boundary], ["A", "B", "C"])

    def test_buying_promotes_better_constraint_quality_only_inside_band(self) -> None:
        intent = RerankIntent(
            query="",
            intent_mode="buying",
            hard_constraints={"color": ["black"]},
        )
        items = [
            scored("RED", 1.00, 1, details={"Color": "Red"}),
            scored("BLACK", 0.99, 2, details={"Color": "Black"}),
            scored("LOW", 0.50, 3, details={"Color": "Black"}),
        ]

        ranked = rerank(
            intent,
            items,
            policy_config=PolicyConfig(near_tie_threshold=0.05),
        )

        self.assertEqual([item.candidate.parent_asin for item in ranked], ["BLACK", "RED", "LOW"])
        self.assertEqual(ranked[0].policy_adjustments["hard_constraint_violations"], 0.0)
        self.assertEqual(ranked[1].policy_adjustments["hard_constraint_violations"], 1.0)

    def test_buying_has_no_diversity_policy(self) -> None:
        items = [
            scored("DUPLICATE_A", 1.0, 1, title="same shoe"),
            scored("DUPLICATE_B", 1.0, 2, title="same shoe"),
            scored("DIVERSE", 1.0, 3, title="different sandal"),
        ]

        ranked = rerank(RerankIntent(query="", intent_mode="buying"), items)

        self.assertEqual(
            [item.candidate.parent_asin for item in ranked],
            ["DUPLICATE_A", "DUPLICATE_B", "DIVERSE"],
        )

    def test_temporary_message_parser_does_not_create_listwise_constraints(self) -> None:
        intent = intent_from_message("Avoid red shoes", intent_mode="buying")
        items = [
            scored("RED", 1.00, 1, details={"Color": "Red"}),
            scored("BLACK", 0.99, 2, details={"Color": "Black"}),
        ]

        ranked = rerank(
            intent,
            items,
            policy_config=PolicyConfig(near_tie_threshold=1.0),
        )

        self.assertEqual(intent.hard_constraints, {})
        self.assertEqual([item.candidate.parent_asin for item in ranked], ["RED", "BLACK"])

    def test_similarity_v1_removes_fixed_constraint_tokens_globally(self) -> None:
        self.assertTrue(hasattr(reranker_module, "_product_similarity"))
        first = candidate("A", 1, title="black shoes alpha")
        second = candidate("B", 2, title="black shoes beta")
        title_only = PolicyConfig(
            title_similarity_weight=1.0,
            category_similarity_weight=0.0,
            feature_similarity_weight=0.0,
            store_similarity_weight=0.0,
        )

        unconstrained = reranker_module._product_similarity(
            first,
            second,
            RerankIntent(query=""),
            title_only,
        )
        constrained = reranker_module._product_similarity(
            first,
            second,
            RerankIntent(query="", hard_constraints={"color": ["black"]}),
            title_only,
        )

        self.assertAlmostEqual(unconstrained, 0.5)
        # V1 removes "black" from every similarity field. This is intentionally
        # testable even though another semantic use of that token may be lost.
        self.assertAlmostEqual(constrained, 1.0 / 3.0)

    def test_similarity_renormalizes_positive_field_weights(self) -> None:
        self.assertTrue(hasattr(reranker_module, "_product_similarity"))
        first = candidate("A", 1, title="same", store="One")
        second = candidate("B", 2, title="same", store="Two")
        config = PolicyConfig(
            title_similarity_weight=0.4,
            category_similarity_weight=0.0,
            feature_similarity_weight=0.0,
            store_similarity_weight=0.0,
        )

        self.assertEqual(
            reranker_module._product_similarity(
                first,
                second,
                RerankIntent(query=""),
                config,
            ),
            1.0,
        )

    def test_zero_redundancy_weight_disables_diversity_reordering(self) -> None:
        items = [
            scored("P", 1.0, 1, title="same"),
            scored("DUP", 1.0, 2, title="same"),
            scored("DIVERSE", 1.0, 3, title="different"),
        ]

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=PolicyConfig(
                protected_prefix=1,
                browsing_redundancy_weight=0.0,
                promotion_boundary=0,
            ),
        )

        self.assertEqual([item.candidate.parent_asin for item in ranked], ["P", "DUP", "DIVERSE"])

    def test_browsing_protects_prefix_and_diversifies_inside_one_band(self) -> None:
        items = [
            scored("P1", 1.000, 1, title="retro black sneaker"),
            scored("P2", 0.990, 2, title="formal leather shoe"),
            scored("P3", 0.980, 3, title="running trainer"),
            scored("DUP", 0.900, 4, title="retro black sneaker"),
            scored("DIVERSE", 0.899, 5, title="trail sandal"),
            scored("LAST", 0.898, 6, title="retro black sneaker"),
        ]

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=PolicyConfig(promotion_boundary=0),
        )

        self.assertEqual([item.candidate.parent_asin for item in ranked[:3]], ["P1", "P2", "P3"])
        self.assertEqual(ranked[3].candidate.parent_asin, "DIVERSE")

    def test_browsing_never_crosses_relevance_bands(self) -> None:
        items = [
            scored("P1", 1.0, 1, title="same"),
            scored("P2", 0.99, 2, title="same"),
            scored("P3", 0.98, 3, title="same"),
            scored("HIGH_DUP", 0.90, 4, title="same"),
            scored("LOW_DIVERSE", 0.80, 5, title="different"),
        ]

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=PolicyConfig(promotion_boundary=0),
        )

        self.assertLess(
            next(item.final_rank for item in ranked if item.candidate.parent_asin == "HIGH_DUP"),
            next(item.final_rank for item in ranked if item.candidate.parent_asin == "LOW_DIVERSE"),
        )

    def test_products_selected_in_earlier_bands_affect_later_redundancy(self) -> None:
        items = [
            scored("P1", 1.000, 1, title="protected one"),
            scored("P2", 0.990, 2, title="protected two"),
            scored("P3", 0.980, 3, title="protected three"),
            scored("EARLIER", 0.900, 4, title="retro sneaker"),
            scored("LATER_DUP", 0.800, 5, title="retro sneaker"),
            scored("LATER_DIVERSE", 0.799, 6, title="trail sandal"),
        ]

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=PolicyConfig(promotion_boundary=0),
        )

        self.assertLess(
            next(item.final_rank for item in ranked if item.candidate.parent_asin == "LATER_DIVERSE"),
            next(item.final_rank for item in ranked if item.candidate.parent_asin == "LATER_DUP"),
        )

    def test_browsing_leaves_candidates_after_rerank_pool_in_base_order(self) -> None:
        items = [
            scored("P", 1.0, 1, title="same"),
            scored("POOL", 1.0, 2, title="same"),
            scored("TAIL_A", 1.0, 3, title="same"),
            scored("TAIL_B", 1.0, 4, title="different"),
        ]

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=PolicyConfig(
                protected_prefix=1,
                rerank_pool_size=2,
                promotion_boundary=0,
            ),
        )

        self.assertEqual([item.candidate.parent_asin for item in ranked[2:]], ["TAIL_A", "TAIL_B"])

    def test_browsing_mmr_cannot_cross_constraint_quality_partition(self) -> None:
        intent = RerankIntent(
            query="",
            intent_mode="browsing",
            hard_constraints={"color": ["black"]},
        )
        items = [
            scored("P1", 1.000, 1, title="same"),
            scored("P2", 0.990, 2, title="same"),
            scored("P3", 0.980, 3, title="same"),
            scored("VALID_DUP", 0.900, 4, title="same", details={"Color": "Black"}),
            scored("INVALID_DIVERSE", 0.899, 5, title="different", details={"Color": "Red"}),
        ]

        ranked = rerank(intent, items, policy_config=PolicyConfig(promotion_boundary=0))

        self.assertEqual(ranked[3].candidate.parent_asin, "VALID_DUP")

    def test_selection_time_guard_allows_meaningful_boundary_promotion(self) -> None:
        items = [
            scored("P", 1.0, 1, title="same shoe"),
            scored("A", 1.0, 2, title="same shoe"),
            scored("B", 1.0, 3, title="same shoe"),
            scored("C", 1.0, 4, title="same shoe"),
            scored("DIVERSE", 1.0, 5, title="different sandal"),
        ]
        config = PolicyConfig(
            protected_prefix=1,
            near_tie_threshold=1.0,
            promotion_boundary=4,
            promotion_min_redundancy_gain=0.5,
            title_similarity_weight=1.0,
            category_similarity_weight=0.0,
            feature_similarity_weight=0.0,
            store_similarity_weight=0.0,
        )

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=config,
        )

        diverse = next(
            item for item in ranked if item.candidate.parent_asin == "DIVERSE"
        )
        self.assertLess(diverse.final_rank, 5)

    def test_selection_time_guard_defers_failed_outsider_until_after_boundary(self) -> None:
        items = [
            scored("P", 1.0, 1, title="same shoe"),
            scored("A", 1.0, 2, title="same shoe"),
            scored("B", 1.0, 3, title="same shoe"),
            scored("C", 1.0, 4, title="same shoe"),
            scored("DIVERSE", 1.0, 5, title="different sandal"),
        ]
        config = PolicyConfig(
            protected_prefix=1,
            near_tie_threshold=1.0,
            promotion_boundary=4,
            promotion_min_redundancy_gain=1.1,
            title_similarity_weight=1.0,
            category_similarity_weight=0.0,
            feature_similarity_weight=0.0,
            store_similarity_weight=0.0,
        )

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=config,
        )

        self.assertEqual(
            [item.candidate.parent_asin for item in ranked[:4]],
            ["P", "A", "B", "C"],
        )
        self.assertEqual(ranked[4].candidate.parent_asin, "DIVERSE")

    def test_deferred_candidate_recomputes_against_actual_selected_sequence(self) -> None:
        items = [
            scored("P", 1.0, 1, title="p"),
            scored("A", 1.0, 2, title="p c"),
            scored("B", 1.0, 3, title="p c"),
            scored("C", 1.0, 4, title="p c"),
            scored("D", 1.0, 5, title="d"),
        ]
        config = PolicyConfig(
            protected_prefix=1,
            near_tie_threshold=1.0,
            promotion_boundary=4,
            promotion_min_redundancy_gain=0.75,
            title_similarity_weight=1.0,
            category_similarity_weight=0.0,
            feature_similarity_weight=0.0,
            store_similarity_weight=0.0,
        )

        ranked = rerank(
            RerankIntent(query="", intent_mode="browsing"),
            items,
            policy_config=config,
        )
        by_id = {item.candidate.parent_asin: item for item in ranked}

        self.assertEqual(by_id["A"].final_rank, 2)
        self.assertEqual(by_id["D"].final_rank, 3)
        self.assertEqual(by_id["D"].policy_adjustments["selected_at_step"], 3.0)
        self.assertEqual(by_id["D"].final_score, by_id["D"].base_relevance_score)
        self.assertGreater(by_id["D"].policy_adjustments["policy_swap_count"], 0.0)
        self.assertEqual(by_id["D"].policy_adjustments["normalized_score_range"], 0.0)
        self.assertEqual(by_id["D"].policy_adjustments["policy_band_count"], 1.0)
        self.assertEqual(by_id["D"].policy_adjustments["policy_band_size"], 4.0)

    def test_nearer_around_budget_candidate_ranks_above_farther_candidate(self) -> None:
        intent = RerankIntent(
            query="",
            budget=BudgetConstraint("around", 100.0),
        )
        farther = candidate("FAR", 1, price=145.0)
        nearer = candidate("NEAR", 2, price=100.0)

        ranked = rank_candidates(intent, [farther, nearer], ScoringConfig())

        self.assertEqual([item.candidate.parent_asin for item in ranked], ["NEAR", "FAR"])

    def test_reranker_returns_the_complete_pool_with_all_ranks(self) -> None:
        intent = RerankIntent(query="running shoes", intent_mode="uncertain")
        candidates = [
            candidate("B", 2, title="running shoes"),
            candidate("A", 1, title="formal shoes"),
            candidate("C", 3, title="running socks"),
        ]

        scored = score_candidates(intent, candidates, ScoringConfig())
        ranked = rerank(intent, scored, ScoringConfig())

        self.assertEqual(len(ranked), 3)
        self.assertEqual(sorted(item.base_score_rank for item in ranked), [1, 2, 3])
        self.assertEqual([item.final_rank for item in ranked], [1, 2, 3])
        self.assertTrue(all(
            item.policy_adjustments.get("mmr_selection_utility") == 0.0
            for item in ranked
        ))
        self.assertTrue(all(
            item.final_score == item.base_relevance_score
            for item in ranked
        ))

    def test_ties_are_deterministic_by_bm25_rank_then_parent_asin(self) -> None:
        intent = RerankIntent(query="")
        candidates = [candidate("C", 2), candidate("B", 1), candidate("A", 1)]

        first = rank_candidates(intent, candidates, ScoringConfig())
        second = rank_candidates(intent, list(reversed(candidates)), ScoringConfig())

        expected = ["A", "B", "C"]
        self.assertEqual([item.candidate.parent_asin for item in first], expected)
        self.assertEqual([item.candidate.parent_asin for item in second], expected)

    def test_candidates_and_product_metadata_are_not_mutated(self) -> None:
        source = [candidate("A", 1, title="Black shoe", features=["waterproof"])]
        before = copy.deepcopy(source)

        rank_candidates(RerankIntent(query="black waterproof shoe"), source, ScoringConfig())

        self.assertEqual(source, before)

    def test_normalized_contract_rejects_ground_truth(self) -> None:
        with self.assertRaises(TypeError):
            RerankIntent(query="shoes", ground_truth="TARGET")  # type: ignore[call-arg]


if __name__ == "__main__":
    unittest.main()
