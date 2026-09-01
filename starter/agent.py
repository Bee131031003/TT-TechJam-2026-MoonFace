from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping, Sequence

from starter.embedding import MODEL_CACHE_DIR
from starter.retrieval import HybridRetriever, RetrievalResult
from starter.reranker import (
    Candidate,
    RankedCandidate,
    ScoringConfig,
    intent_from_message,
    rank_candidates,
)


DEFAULT_ARTIFACT_DIR = Path("data/embeddings/multi-qa-minilm-l6-cos-v1-v1")

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "some",
    "that", "the", "this", "to", "want", "with", "would", "you", "looking",
}
ATTRIBUTE_KEYS = (
    "category",
    "brand",
    "material",
    "color",
    "size",
    "style",
    "budget",
    "feature",
    "use_case",
)
NO_PREFERENCE_PATTERNS = (
    "no preference",
    "don't care",
    "do not care",
    "doesn't matter",
    "does not matter",
    "any color",
    "any size",
    "any material",
    "not picky",
    "not particular",
)
HARD_HINTS = (
    "need",
    "must",
    "required",
    "look for",
    "looking for",
    "exactly",
    "only",
    "specific",
    "key requirement",
    "need to find",
)
SOFT_HINTS = (
    "prefer",
    "would like",
    "like",
    "ideally",
    "maybe",
    "consider",
    "interested in",
    "thinking of",
)
CATEGORY_WORDS = {
    "shoe", "shoes", "sneaker", "sneakers", "boot", "boots", "bootie", "heel", "heels",
    "sandals", "sandal", "slipper", "slippers", "jacket", "jackets", "dress", "dresses",
    "coat", "coats", "pants", "trouser", "trousers", "shorts", "hat", "hats", "bag", "bags",
    "watch", "watches", "sunglasses", "gloves", "belt", "belts", "wallet", "wallets",
}
BRAND_WORDS = {
    "nike", "adidas", "puma", "under armour", "new balance", "asics", "converse", "vans",
    "reebok", "skechers", "fila", "columbia", "patagonia", "north face", "timberland",
    "gucci", "prada", "coach", "levi", "levis", "h&m", "uniqlo", "gap", "old navy", "amazon essentials",
}
MATERIAL_WORDS = {
    "cotton", "polyester", "nylon", "leather", "wool", "spandex", "silk", "rayon", "linen",
    "canvas", "denim", "mesh", "suede", "rubber", "metal", "fleece", "fabric",
}
COLOR_WORDS = {
    "black", "white", "blue", "red", "pink", "green", "brown", "gray", "grey", "purple",
    "yellow", "orange", "beige", "tan", "navy", "gold", "silver", "maroon", "teal",
}
SIZE_WORDS = {
    "xs", "s", "m", "l", "xl", "xxl", "xsmall", "small", "medium", "large", "xlarge",
    "size 4", "size 5", "size 6", "size 7", "size 8", "size 9", "size 10", "size 11",
    "size 12",
}
STYLE_WORDS = {
    "casual", "formal", "athletic", "running", "hiking", "travel", "work", "outdoor",
    "everyday", "minimalist", "classic", "vintage", "sporty", "dressy", "business", "winter",
    "summer",
}
FEATURE_WORDS = {
    "waterproof", "breathable", "insulated", "lightweight", "padded", "memory foam",
    "non-slip", "slip resistant", "machine washable", "durable", "supportive", "flexible",
    "shock absorbent", "sturdy", "easy care",
}
USE_CASE_WORDS = {
    "running", "hiking", "gym", "travel", "everyday", "office", "work", "outdoor", "wedding",
    "winter", "summer", "daily wear", "walking", "camping",
}


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)

# Split the user message into words, remove one-character tokens and stopwords.
def _terms(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 1 and token.lower() not in STOPWORDS
    ]


def _default_state() -> dict[str, object]:
    return {key: None for key in ATTRIBUTE_KEYS}


def _empty_constraint_map() -> dict[str, list[str] | float]:
    return {key: [] for key in ATTRIBUTE_KEYS if key != "budget"} | {"budget": 0.0}


def _empty_excluded_map() -> dict[str, list[str]]:
    return {key: [] for key in ("category", "brand", "material", "color", "size", "style", "feature", "use_case")}


def _dedupe(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value).strip().lower()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
    return output


def _match_any_phrase(text: str, phrases: set[str]) -> list[str]:
    found: list[str] = []
    lowered = text.lower()
    for phrase in sorted(phrases, key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", lowered):
            found.append(phrase)
    return found


def _extract_budget(message: str) -> float | None:
    text = message.lower()
    match = re.search(r"(?:under|below|less than|up to|at most|max(?:imum)?|around|about|approximately|roughly|budget(?: around)?(?: of)?)\s*\$?\s*(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    return float(match.group(1))


def _extract_by_keywords(message: str, keywords: set[str]) -> list[str]:
    lowered = message.lower()
    values: list[str] = []
    for keyword in sorted(keywords, key=len, reverse=True):
        if re.search(rf"\b{re.escape(keyword)}\b", lowered):
            values.append(keyword)
    return _dedupe(values)


def _is_no_preference(message: str) -> dict[str, bool]:
    lowered = message.lower()
    output: dict[str, bool] = {"category": False, "brand": False, "material": False, "color": False, "size": False, "style": False, "feature": False, "use_case": False}
    for attribute, key in {
        "material": ("material",),
        "color": ("color",),
        "size": ("size",),
        "style": ("style",),
        "feature": ("feature",),
        "use_case": ("use case", "usage"),
        "category": ("category",),
        "brand": ("brand",),
    }.items():
        key_text = " ".join(key)
        if key_text in lowered and any(pattern in lowered for pattern in NO_PREFERENCE_PATTERNS):
            output[attribute] = True
    return output


def _attribute_has_exclusion(text: str, key: str) -> bool:
    lowered = text.lower()
    exclusion_phrases = ("avoid", "except", "don't want", "do not want", "not ")
    if key == "brand":
        return any(phrase in lowered for phrase in exclusion_phrases)
    if key in {"material", "color", "size", "style", "feature", "use_case", "category"}:
        return key in lowered and any(phrase in lowered for phrase in exclusion_phrases)
    return any(phrase in lowered for phrase in exclusion_phrases)


def _attribute_has_no_preference(text: str, key: str) -> bool:
    lowered = text.lower()
    if key in {"material", "color", "size", "style", "feature", "use_case", "category", "brand"}:
        return key in lowered and any(pattern in lowered for pattern in NO_PREFERENCE_PATTERNS)
    return False


def _classify_scenario(message: str, inferred_hard: dict[str, list[str] | float], previous_state: dict[str, object] | None) -> str:
    lowered = message.lower()
    override = any(
        phrase in lowered for phrase in (
            "ignore my earlier preference",
            "ignore earlier preference",
            "change my mind",
            "changed my mind",
            "actually, ignore",
            "instead, i want",
            "i meant",
        )
    )
    if override:
        return "intent_override"
    no_pref = _is_no_preference(message)
    if any(no_pref.values()):
        return "boundary"

    hard_present = False
    for value in inferred_hard.values():
        if isinstance(value, list):
            if value:
                hard_present = True
                break
        elif isinstance(value, (float, int)):
            if value not in (0.0, 0):
                hard_present = True
                break
        elif value not in (None, ""):
            hard_present = True
            break

    if hard_present or any(phrase in lowered for phrase in ("need", "must", "looking for", "specific", "requirement")):
        return "buying"
    return "browsing"


def _merge_state(previous_state: dict[str, object] | None, parsed: dict[str, object]) -> dict[str, object]:
    merged = dict(_default_state())
    if previous_state:
        for key, value in previous_state.items():
            if key in merged:
                merged[key] = value
    for key in ATTRIBUTE_KEYS:
        if key == "budget":
            value = parsed.get("hard_constraints", {}).get(key)
            if value in (None, 0.0):
                value = parsed.get("soft_preferences", {}).get(key)
            if value not in (None, 0.0):
                merged[key] = float(value)
        else:
            values = parsed.get("hard_constraints", {}).get(key, [])
            if not values:
                values = parsed.get("soft_preferences", {}).get(key, [])
            if values:
                merged[key] = values[0]
            elif parsed.get("excluded", {}).get(key):
                merged[key] = None
    return merged


def extract_conversation_intent(
    message: str,
    user_profile: dict | None = None,
    previous_state: dict[str, object] | None = None,
) -> dict:
    text = message or ""
    lower = text.lower()
    hard_constraints = _empty_constraint_map()
    soft_preferences = _empty_constraint_map()
    excluded = _empty_excluded_map()
    no_preference = _is_no_preference(text)

    detected_values: dict[str, list[str]] = {key: [] for key in ATTRIBUTE_KEYS if key != "budget"}
    detected_values["category"] = _extract_by_keywords(text, CATEGORY_WORDS)
    detected_values["brand"] = _extract_by_keywords(text, BRAND_WORDS)
    detected_values["material"] = _extract_by_keywords(text, MATERIAL_WORDS)
    detected_values["color"] = _extract_by_keywords(text, COLOR_WORDS)
    detected_values["size"] = _extract_by_keywords(text, SIZE_WORDS)
    detected_values["style"] = _extract_by_keywords(text, STYLE_WORDS)
    detected_values["feature"] = _extract_by_keywords(text, FEATURE_WORDS)
    detected_values["use_case"] = _extract_by_keywords(text, USE_CASE_WORDS)

    budget = _extract_budget(text)
    if budget is not None:
        if any(phrase in lower for phrase in ("under ", "below ", "less than ", "up to ", "at most ", "maximum")):
            hard_constraints["budget"] = budget
        else:
            soft_preferences["budget"] = budget

    for key in ("category", "brand", "material", "color", "size", "style", "feature", "use_case"):
        values = detected_values.get(key, [])
        if not values:
            continue
        if _attribute_has_exclusion(text, key):
            excluded[key] = values
            continue
        if _attribute_has_no_preference(text, key) and "prefer" not in lower and any(phrase not in lower for phrase in SOFT_HINTS):
            continue
        if any(phrase in lower for phrase in HARD_HINTS):
            hard_constraints[key] = values
        elif any(phrase in lower for phrase in SOFT_HINTS) or "prefer" in lower:
            soft_preferences[key] = values
        else:
            hard_constraints[key] = values

    if not any(hard_constraints[key] for key in hard_constraints if key != "budget") and not any(soft_preferences[key] for key in soft_preferences if key != "budget"):
        for key in ("material", "color", "size", "style", "feature", "use_case", "category", "brand"):
            if no_preference.get(key):
                if key in hard_constraints:
                    hard_constraints[key] = []
                if key in soft_preferences:
                    soft_preferences[key] = []

    scenario = _classify_scenario(text, hard_constraints, previous_state)
    state = _merge_state(previous_state, {"hard_constraints": hard_constraints, "soft_preferences": soft_preferences, "excluded": excluded})
    query_parts: list[str] = []
    for key in ("color", "material", "category", "style", "feature", "use_case"):
        values = hard_constraints.get(key, [])
        if values:
            query_parts.extend(values)
    for key in ("color", "material", "category", "style", "feature", "use_case"):
        values = soft_preferences.get(key, [])
        if values:
            query_parts.extend(values)
    if hard_constraints.get("budget") not in (None, 0.0):
        query_parts.append(f"under ${float(hard_constraints['budget']):.0f}")
    elif soft_preferences.get("budget") not in (None, 0.0):
        query_parts.append(f"around ${float(soft_preferences['budget']):.0f}")
    query = ", ".join(dict.fromkeys(query_parts))

    return {
        "query": query,
        "hard_constraints": {key: list(value) if isinstance(value, list) else value for key, value in hard_constraints.items()},
        "soft_preferences": {key: list(value) if isinstance(value, list) else value for key, value in soft_preferences.items()},
        "excluded": {key: list(value) for key, value in excluded.items()},
        "user_profile": user_profile or {},
        "conversation_state": {
            "mode": scenario,
            "state": state,
            "hard_constraints": {key: list(value) if isinstance(value, list) else value for key, value in hard_constraints.items()},
            "soft_preferences": {key: list(value) if isinstance(value, list) else value for key, value in soft_preferences.items()},
            "excluded": {key: list(value) for key, value in excluded.items()},
        },
    }



class Agent:
    """Hybrid candidate retrieval followed by deterministic local reranking."""

    def __init__(
        self,
        catalog_path: str | Path = "data/catalog.jsonl",
        scoring_config: ScoringConfig | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.catalog_path = Path(catalog_path)
        self.scoring_config = scoring_config or ScoringConfig()
        self.retriever = retriever or HybridRetriever.from_local_artifact(
            catalog_path=self.catalog_path,
            artifact_dir=DEFAULT_ARTIFACT_DIR,
            model_dir=MODEL_CACHE_DIR,
        )
        self.catalog_by_asin = self.retriever.catalog_by_asin
        self._sessions: dict[str, dict] = {}
        self._conversation_states: dict[str, dict[str, object]] = {}
        self._last_intents: dict[str, dict[str, object]] = {}
        self._message_history: dict[str, list[str]] = {}
        self._rankings: dict[str, list[RankedCandidate]] = {}

    def reset(self, session_id: str, user_profile: dict) -> None:
        # The profile is anonymized and may be used for personalization.
        self._sessions[session_id] = dict(user_profile)
        self._conversation_states[session_id] = _default_state()
        self._last_intents.pop(session_id, None)
        self._message_history[session_id] = []
        self._rankings.pop(session_id, None)

    def _candidate_from_retrieval(self, result: RetrievalResult) -> Candidate:
        return Candidate(
            parent_asin=result.parent_asin,
            product=self.catalog_by_asin[result.parent_asin],
            retrieval_rank=result.retrieval_rank,
            bm25_rank=result.bm25_rank,
            bm25_score=result.bm25_score,
            dense_rank=result.dense_rank,
            dense_score=result.dense_score,
        )

    def ranking_diagnostics(self, session_id: str) -> list[RankedCandidate]:
        """Return the complete most-recent ranking for offline inspection."""
        return list(self._rankings.get(session_id, []))

    def conversation_state(self, session_id: str) -> dict[str, object]:
        """Return the current conversation state for offline inspection."""
        return dict(self._conversation_states.get(session_id, _default_state()))

    def last_intent(self, session_id: str) -> dict[str, object] | None:
        """Return the most-recent extracted conversation intent for offline inspection."""
        return self._last_intents.get(session_id)

    def respond(
        self,
        session_id: str,
        user_message: str,
        turn: int,
        top_k: int,
    ) -> dict:
        if session_id not in self._sessions:
            raise RuntimeError("reset must be called before respond")

        extracted_intent = extract_conversation_intent(
            user_message,
            user_profile=self._sessions[session_id],
            previous_state=self._conversation_states.get(session_id),
        )
        self._conversation_states[session_id] = extracted_intent["conversation_state"]["state"]
        self._last_intents[session_id] = extracted_intent
        mode = extracted_intent["conversation_state"]["mode"]

        if turn == 1:
            self._message_history[session_id] = [user_message]
        elif mode == "intent_override":
            category = self._conversation_states[session_id].get("category")
            if category:
                self._message_history[session_id] = [f"I'm looking for {category}. {user_message}"]
            else:
                self._message_history[session_id] = [user_message]
        else:
            self._message_history[session_id].append(user_message)

        cumulative_query = " ".join(self._message_history[session_id])
        intent = intent_from_message(
            cumulative_query,
            self._sessions[session_id],
        )

        retrieval_results = self.retriever.retrieve(intent.query, limit=50)
        candidates = [
            self._candidate_from_retrieval(item)
            for item in retrieval_results
        ]
        ranked = rank_candidates(intent, candidates, self.scoring_config)
        self._rankings[session_id] = ranked
        recommendations = [
            {"parent_asin": item.candidate.parent_asin}
            for item in ranked[:top_k]
        ]
        return {
            "message": "Here are the closest matches I found.",
            "ask_attribute": None,
            "recommendations": recommendations,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }
