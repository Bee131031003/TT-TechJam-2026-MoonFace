from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable

from evaluator.local_evaluator import (
    MAX_TURNS,
    TOP_K,
    catalog_index,
    coarse_category,
    customer_reply,
    initial_message,
    load_jsonl,
    materialize_hidden_fields,
    normalize_recommendations,
)
from starter.agent import Agent
from starter.reranker import RankedCandidate


def _ratio(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else round(numerator / denominator, 6)


def _eligible_turns(session: dict) -> list[dict]:
    return [turn for turn in session.get("turns", []) if turn.get("eligible")]


def aggregate_diagnostics(sessions: list[dict]) -> dict:
    candidate_sessions = 0
    final_top_10_sessions = 0
    promotable_sessions = 0
    promoted_sessions = 0
    at_risk_sessions = 0
    damaged_sessions = 0
    base_movements: list[float] = []
    final_movements: list[float] = []

    for session in sessions:
        turns = _eligible_turns(session)
        present = [turn for turn in turns if turn.get("target_in_candidate_pool")]
        if present:
            candidate_sessions += 1
        if any((turn.get("target_rank_after_policy") or 10**9) <= 10 for turn in present):
            final_top_10_sessions += 1

        promotable = [turn for turn in present if (turn.get("target_rank_before") or 0) > 10]
        if promotable:
            promotable_sessions += 1
        if any((turn.get("target_rank_after_policy") or 10**9) <= 10 for turn in promotable):
            promoted_sessions += 1

        at_risk = [turn for turn in present if (turn.get("target_rank_before") or 10**9) <= 10]
        if at_risk:
            at_risk_sessions += 1
        if any((turn.get("target_rank_after_policy") or 0) > 10 for turn in at_risk):
            damaged_sessions += 1

        for turn in present:
            before = turn.get("target_rank_before")
            after_base = turn.get("target_rank_after_base_score")
            after_policy = turn.get("target_rank_after_policy")
            if before is not None and after_base is not None:
                base_movements.append(float(before - after_base))
            if before is not None and after_policy is not None:
                final_movements.append(float(before - after_policy))

    return {
        "session_count": len(sessions),
        "candidate_recall_at_50": _ratio(candidate_sessions, len(sessions)),
        "conditional_rerank_success_at_10": _ratio(final_top_10_sessions, candidate_sessions),
        "promotion_at_10": _ratio(promoted_sessions, promotable_sessions),
        "damage_rate": _ratio(damaged_sessions, at_risk_sessions),
        "average_target_rank_movement_after_base": round(
            sum(base_movements) / len(base_movements), 6
        ) if base_movements else 0.0,
        "average_target_rank_movement_after_policy": round(
            sum(final_movements) / len(final_movements), 6
        ) if final_movements else 0.0,
        "counts": {
            "target_present_sessions": candidate_sessions,
            "target_final_top_10_sessions": final_top_10_sessions,
            "promotable_sessions": promotable_sessions,
            "promoted_sessions": promoted_sessions,
            "at_risk_sessions": at_risk_sessions,
            "damaged_sessions": damaged_sessions,
            "eligible_target_observations": len(final_movements),
        },
    }


def _matches_case(session: dict, case: str) -> bool:
    turns = _eligible_turns(session)
    present = [turn for turn in turns if turn.get("target_in_candidate_pool")]
    if case == "promoted_into_top_10":
        return any(
            (turn.get("target_rank_before") or 0) > 10
            and (turn.get("target_rank_after_policy") or 10**9) <= 10
            for turn in present
        )
    if case == "damaged_out_of_top_10":
        return any(
            (turn.get("target_rank_before") or 10**9) <= 10
            and (turn.get("target_rank_after_policy") or 0) > 10
            for turn in present
        )
    if case == "absent_from_candidate_pool":
        return not present
    return False


def select_representative_sessions(sessions: list[dict], limit: int = 5) -> list[dict]:
    selected: list[dict] = []
    used: set[str] = set()
    for case in ("promoted_into_top_10", "damaged_out_of_top_10", "absent_from_candidate_pool"):
        match = next(
            (session for session in sessions if session.get("sample_id") not in used and _matches_case(session, case)),
            None,
        )
        if match is not None:
            used.add(str(match.get("sample_id")))
            selected.append({**match, "diagnostic_case": case})
    for session in sessions:
        if len(selected) >= limit:
            break
        sample_id = str(session.get("sample_id"))
        if sample_id in used:
            continue
        used.add(sample_id)
        selected.append({**session, "diagnostic_case": "additional_example"})
    return selected[:limit]


def candidate_diagnostic(item: RankedCandidate) -> dict:
    return {
        "parent_asin": item.candidate.parent_asin,
        "title": item.candidate.product.get("title"),
        "price": item.candidate.product.get("price"),
        "retrieval_rank": item.candidate.retrieval_rank,
        "original_bm25_rank": item.candidate.bm25_rank,
        "original_bm25_score": item.candidate.bm25_score,
        "dense_rank": item.candidate.dense_rank,
        "dense_score": item.candidate.dense_score,
        "signals": {
            "retrieval_rank_signal": item.signals.retrieval_rank_signal,
            "query_coverage": item.signals.query_coverage,
            "field_coverages": dict(item.signals.field_coverages),
            "query_terms": list(item.signals.query_terms),
            "matched_query_terms": list(item.signals.matched_query_terms),
            "budget_compatible": item.signals.budget_compatible,
            "budget_violation": item.signals.budget_violation,
            "negative_violation": item.signals.negative_violation,
            "matched_exclusions": list(item.signals.matched_exclusions),
        },
        "weighted_contributions": dict(item.weighted_contributions),
        "base_relevance_score": item.base_relevance_score,
        "base_score_rank": item.base_score_rank,
        "policy_adjustments": dict(item.policy_adjustments),
        "final_score": item.final_score,
        "final_rank": item.final_rank,
    }


def collect_diagnostics(
    agent: Agent,
    samples: Iterable[dict],
    catalog_ids: set[str],
    categories: dict[str, list[str]],
    products: dict[str, dict],
    retrieval_capture: Callable[[str, str], dict] | None = None,
) -> list[dict]:
    sessions: list[dict] = []
    for sample in samples:
        session_id = f"diagnostic_{sample['sample_id']}"
        agent.reset(session_id, sample["user_profile"])
        target = str(sample["ground_truth"]["parent_asin"])
        intent_card, behavior = materialize_hidden_fields(sample, products)
        effective_sample = {**sample, "intent_card": intent_card, "behavior": behavior}
        disclosed: set[str] = set()
        boundary_used = False
        override_applied = sample["scenario_type"] != "intent_override"
        user_message = initial_message(
            effective_sample,
            coarse_category(categories.get(target, [])),
            disclosed,
        )
        turn_diagnostics: list[dict] = []

        for turn in range(1, MAX_TURNS + 1):
            eligible = override_applied
            retrieval_record = (
                retrieval_capture(user_message, target)
                if retrieval_capture is not None and eligible
                else None
            )
            response = agent.respond(session_id, user_message, turn, TOP_K)
            ranked = agent.ranking_diagnostics(session_id)
            target_item = next(
                (item for item in ranked if item.candidate.parent_asin == target),
                None,
            )
            turn_record = {
                "turn": turn,
                "eligible": eligible,
                "user_message": user_message,
                "target_in_candidate_pool": target_item is not None,
                "target_rank_before": None if target_item is None else (
                    target_item.candidate.retrieval_rank
                    if target_item.candidate.retrieval_rank is not None
                    else target_item.candidate.bm25_rank
                ),
                "target_rank_after_base_score": None if target_item is None else target_item.base_score_rank,
                "target_rank_after_policy": None if target_item is None else target_item.final_rank,
                "target_breakdown": None if target_item is None else candidate_diagnostic(target_item),
                "top_final_candidate": None if not ranked else candidate_diagnostic(ranked[0]),
            }
            if retrieval_record is not None:
                turn_record["retrieval"] = retrieval_record
            turn_diagnostics.append(turn_record)

            returned = normalize_recommendations(response.get("recommendations"), catalog_ids)
            if eligible and target in returned:
                break
            if turn == MAX_TURNS:
                break
            override = effective_sample.get("behavior", {}).get("override") or {}
            if not override_applied and turn + 1 == int(override.get("turn", 3)):
                override_applied = True
                new_value = str(override.get("new_value", ""))
                if new_value:
                    disclosed.add(new_value)
                user_message = str(override.get("message", "Actually, please ignore my earlier preference."))
            else:
                user_message, boundary_used = customer_reply(
                    effective_sample,
                    response.get("ask_attribute"),
                    disclosed,
                    boundary_used,
                )

        sessions.append({
            "sample_id": sample["sample_id"],
            "scenario_type": sample["scenario_type"],
            "target_parent_asin": target,
            "turns": turn_diagnostics,
        })
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser(description="Person 3 reranking diagnostics")
    parser.add_argument("--catalog", default="data/catalog.jsonl")
    parser.add_argument("--dataset", default="data/public_set.jsonl")
    parser.add_argument("--output", default="rerank_diagnostics.json")
    args = parser.parse_args()

    samples = load_jsonl(args.dataset)
    catalog_ids, categories, products = catalog_index(args.catalog)
    agent = Agent(args.catalog)
    sessions = collect_diagnostics(agent, samples, catalog_ids, categories, products)
    summary = aggregate_diagnostics(sessions)
    result = {
        **summary,
        "representative_sessions": select_representative_sessions(sessions),
        "sessions": sessions,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
