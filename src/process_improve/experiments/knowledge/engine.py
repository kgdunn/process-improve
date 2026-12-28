"""YAML loader and in-memory query engine for the DOE knowledge graph.

Loads YAML data files at first access (lazy singleton), builds keyword
and topic indices, and provides filtered traversal for ``doe_knowledge()``.
"""

from __future__ import annotations

import operator as _op
import re
from numbers import Integral
from pathlib import Path
from typing import Any

import yaml

from process_improve.experiments.knowledge.models import (
    ConceptNode,
    DecisionRuleNode,
    DesignTypeNode,
    DiagnosticNode,
    KnowledgeGraph,
)

_DATA_DIR = Path(__file__).parent / "data"
_GRAPH: KnowledgeGraph | None = None


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


#: Hard ceiling on YAML file size (SEC-30 / #279). A tampered file or a
#: package-install mishap could ship a YAML anchor-bomb (the
#: "billion laughs" attack); ``safe_load`` resolves anchors and merges,
#: so a small file can expand to gigabytes during parsing. 1 MiB is a
#: comfortable upper bound for any legitimate knowledge-graph YAML we
#: ship -- the current biggest file is well under 100 KiB.
_MAX_YAML_BYTES = 1 * 1024 * 1024


def _load_yaml(filename: str) -> list[dict[str, Any]]:
    """Load a YAML file from the data directory and return its contents.

    *filename* is resolved against :data:`_DATA_DIR` and must stay inside it; a
    value containing ``..`` (or an absolute path) that escapes the data
    directory raises :class:`ValueError` rather than reading an arbitrary file.

    The file size is capped at :data:`_MAX_YAML_BYTES` to defend against a
    tampered file that ships a YAML anchor bomb (SEC-30 / #279).
    """
    base = _DATA_DIR.resolve()
    path = (base / filename).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Refusing to load {filename!r}: path escapes the data directory.")
    if not path.exists():
        return []
    size = path.stat().st_size
    if size > _MAX_YAML_BYTES:
        raise ValueError(
            f"Refusing to load {filename!r}: file size {size} exceeds the "
            f"cap of {_MAX_YAML_BYTES} bytes. Possible YAML anchor bomb."
        )
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, list) else []


def _index_texts(
    index: dict[str, list[tuple[str, str]]],
    node_type: str,
    node_id: str,
    texts: list[str],
) -> None:
    """Add all tokens from *texts* to the keyword *index*."""
    for text in texts:
        for raw_token in text.split():
            clean_token = raw_token.lower().strip(".,;:!?()\"'")
            if len(clean_token) >= 3:
                index.setdefault(clean_token, []).append((node_type, node_id))


def _build_keyword_index(graph: KnowledgeGraph) -> dict[str, list[tuple[str, str]]]:
    """Build a keyword -> [(node_type, node_id), ...] lookup.

    Keywords are extracted from *id*, *display_name* / *title*, and
    *description* / *content* text (split on whitespace, lowered, length >= 3).
    """
    index: dict[str, list[tuple[str, str]]] = {}

    for dt in graph.design_types.values():
        _index_texts(
            index,
            "design_type",
            dt.id,
            [
                dt.id.replace("_", " "),
                dt.display_name,
                *dt.description.values(),
            ],
        )

    for diag in graph.diagnostics.values():
        _index_texts(
            index,
            "diagnostic",
            diag.id,
            [
                diag.id.replace("_", " "),
                diag.display_name,
                diag.visual_pattern,
            ],
        )

    for concept in graph.concepts.values():
        _index_texts(
            index,
            "concept",
            concept.id,
            [
                concept.id.replace("_", " "),
                concept.title,
                *concept.content.values(),
            ],
        )

    # De-duplicate entries within each keyword
    return {k: list(dict.fromkeys(v)) for k, v in index.items()}


def _build_topic_index(graph: KnowledgeGraph) -> dict[str, list[str]]:
    """Build a topic -> [node_id, ...] lookup."""
    index: dict[str, list[str]] = {}

    for dt in graph.design_types.values():
        index.setdefault(dt.category, []).append(dt.id)
        index.setdefault("design_types", []).append(dt.id)

    for rule in graph.decision_rules:
        index.setdefault(rule.topic, []).append(rule.id)
        index.setdefault("decision_rules", []).append(rule.id)

    for diag in graph.diagnostics.values():
        index.setdefault("troubleshooting", []).append(diag.id)
        index.setdefault("diagnostics", []).append(diag.id)

    for concept in graph.concepts.values():
        index.setdefault(concept.topic, []).append(concept.id)
        index.setdefault("statistical_concepts", []).append(concept.id)

    return index


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------


def load_knowledge_graph() -> KnowledgeGraph:
    """Load all YAML data files and build the in-memory knowledge graph.

    The graph is cached as a module-level singleton.  Call
    ``reload_knowledge_graph()`` to force a fresh load.
    """
    global _GRAPH  # noqa: PLW0603
    if _GRAPH is not None:
        return _GRAPH

    graph = KnowledgeGraph()

    # Design types
    for entry in _load_yaml("design_types.yaml"):
        node = DesignTypeNode(
            id=entry["id"],
            display_name=entry["display_name"],
            category=entry["category"],
            description=entry.get("description", {}),
            suitable_for=entry.get("suitable_for", []),
            properties=entry.get("properties", {}),
            min_runs=entry.get("min_runs", {}),
            supports_models=entry.get("supports_models", []),
            can_augment_to=entry.get("can_augment_to", []),
            advantages=entry.get("advantages", []),
            disadvantages=entry.get("disadvantages", []),
            common_misconceptions=entry.get("common_misconceptions", []),
            references=entry.get("references", []),
        )
        graph.design_types[node.id] = node

    # Decision rules
    for entry in _load_yaml("decision_rules.yaml"):
        rule_node = DecisionRuleNode(
            id=entry["id"],
            topic=entry["topic"],
            description=entry["description"],
            conditions=entry.get("conditions", []),
            recommend=entry.get("recommend", {}),
            explanation=entry.get("explanation", {}),
        )
        graph.decision_rules.append(rule_node)

    # Diagnostics
    for entry in _load_yaml("diagnostics.yaml"):
        diagnostic_node = DiagnosticNode(
            id=entry["id"],
            display_name=entry["display_name"],
            visual_pattern=entry["visual_pattern"],
            indicates=entry.get("indicates", []),
            remedies=entry.get("remedies", []),
            severity=entry.get("severity", "moderate"),
        )
        graph.diagnostics[diagnostic_node.id] = diagnostic_node

    # Concepts
    for entry in _load_yaml("concepts.yaml"):
        concept_node = ConceptNode(
            id=entry["id"],
            title=entry["title"],
            topic=entry["topic"],
            content=entry.get("content", {}),
            related_to=entry.get("related_to", []),
            related_questions=entry.get("related_questions", []),
        )
        graph.concepts[concept_node.id] = concept_node

    # Build indices
    graph.keyword_index = _build_keyword_index(graph)
    graph.topic_index = _build_topic_index(graph)

    _GRAPH = graph
    return graph


def reload_knowledge_graph() -> KnowledgeGraph:
    """Force a fresh load of the knowledge graph (useful for testing)."""
    global _GRAPH  # noqa: PLW0603
    _GRAPH = None
    return load_knowledge_graph()


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

_VALID_DETAIL_LEVELS = {"novice", "intermediate", "expert"}
_VALID_TOPICS = {
    "design_selection",
    "design_properties",
    "design_types",
    "analysis_methods",
    "troubleshooting",
    "diagnostics",
    "optimization",
    "statistical_concepts",
    "screening",
    "response_surface",
}


def _extract_detail(content: dict[str, str], detail_level: str) -> str:
    """Return the text for the requested detail level, falling back gracefully."""
    if detail_level in content:
        return content[detail_level].strip()
    # Fallback: intermediate -> novice -> expert -> first available
    for fallback in ("intermediate", "novice", "expert"):
        if fallback in content:
            return content[fallback].strip()
    if content:
        return next(iter(content.values())).strip()
    return ""


_OPS: dict[str, Any] = {
    "==": _op.eq,
    "!=": _op.ne,
    ">=": _op.ge,
    "<=": _op.le,
    ">": _op.gt,
    "<": _op.lt,
    "in": lambda a, b: a in b,
}


def _match_condition(condition: dict[str, Any], context: dict[str, Any]) -> bool:
    """Check whether a single condition matches the given context."""
    key = condition.get("key", "")
    op = condition.get("op", "==")
    value = condition.get("value")

    if key not in context:
        return False

    fn = _OPS.get(op)
    return fn(context[key], value) if fn else False


def _match_all_conditions(conditions: list[dict[str, Any]], context: dict[str, Any]) -> bool:
    """Return True if all conditions match the context."""
    return all(_match_condition(c, context) for c in conditions)


def _tokenize_query(query: str) -> list[str]:
    """Split a query string into lowercase tokens of length >= 3."""
    tokens = re.findall(r"[a-zA-Z0-9_]+", query.lower())
    return [t for t in tokens if len(t) >= 3]


def _keyword_search(graph: KnowledgeGraph, query: str) -> list[tuple[str, str, int]]:
    """Return (node_type, node_id, match_count) ranked by relevance."""
    tokens = _tokenize_query(query)
    if not tokens:
        return []

    scores: dict[tuple[str, str], int] = {}
    for token in tokens:
        for node_type, node_id in graph.keyword_index.get(token, []):
            key = (node_type, node_id)
            scores[key] = scores.get(key, 0) + 1

    ranked = [(nt, nid, score) for (nt, nid), score in scores.items()]
    ranked.sort(key=lambda x: x[2], reverse=True)
    return ranked


# ---------------------------------------------------------------------------
# Topic-specific query handlers
# ---------------------------------------------------------------------------


#: Most factors a context may have for a design to be planned: as many as the Plackett-Burman entry gives.
#: Planning builds the designs, which takes seconds beyond this.
_MOST_FACTORS = 47

#: A context key that recommend_strategy has no input for, so a rule that asks for it answers in its place.
_CURVATURE = "curvature_important"


def _whole(context: dict[str, Any], key: str) -> int | None:
    """Return ``context[key]`` as a count, or None when it is not given.

    Raises
    ------
    ValueError
        If it is anything but a positive whole number.
    """
    value = context.get(key)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():  # 7.0, as JSON can give a count
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"context[{key!r}] must be a positive whole number; got {value!r}.")
    return int(value)


def _strategy_for(context: dict[str, Any], n_factors: int, budget: int | None) -> dict[str, Any]:
    """Return the plan of ``recommend_strategy`` for a context: continuous factors, and one response to optimize.

    ``sequential`` False says that the study is one design with no screening before it, which the planner does for
    factors that prior knowledge has confirmed. From eight factors on it is left to screen them first.
    """
    from process_improve.experiments.factor import Factor, Response, ResponseGoal  # noqa: PLC0415
    from process_improve.experiments.strategy.engine import recommend_strategy  # noqa: PLC0415

    optimize = context["goal"] == "optimization"
    one_design = optimize and context.get("sequential") is False and n_factors <= 7
    factors = [Factor(name=f"X{i + 1}", low=-1, high=1) for i in range(n_factors)]
    return recommend_strategy(
        factors=factors,
        responses=[Response(name="y", goal=ResponseGoal.maximize)] if optimize else None,
        budget=budget,
        hard_to_change_factors=["X1"] if context.get("has_hard_to_change") else None,
        prior_knowledge="The effects of the factors are confirmed." if one_design else None,
    )


def _runs_needed(design: str, n_factors: int) -> float:
    """Return the runs a design that a rule names needs for the factors; infinite when there is none for them."""
    from process_improve.experiments.strategy.budget import (  # noqa: PLC0415
        estimate_rsm_runs,
        estimate_screening_runs,
    )

    if design == "box_behnken" and not 3 <= n_factors <= 7:
        return float("inf")
    estimate = estimate_rsm_runs if design in ("ccd", "box_behnken", "d_optimal") else estimate_screening_runs
    return estimate(n_factors, design)


def _rule_result(rule: DecisionRuleNode, detail_level: str, n_factors: int = 0, budget: int | None = None) -> dict:
    """Return a rule as a result, without the alternatives that need more runs than ``budget``."""
    recommend = dict(rule.recommend)
    if budget is not None:
        recommend["alternatives"] = [
            option
            for option in recommend.get("alternatives", [])
            if _runs_needed(option["design"], n_factors) <= budget
        ]
    return {
        "type": "decision_rule",
        "id": rule.id,
        "description": rule.description,
        "recommendation": recommend,
        "explanation": _extract_detail(rule.explanation, detail_level),
    }


def _stage_for(plan: dict[str, Any], goal: str) -> dict[str, Any]:
    """Return the stage of a plan that answers the goal."""
    stages = [s for s in plan["stages"] if s["stage_name"] != "Confirmation"]
    return stages[-1] if goal == "optimization" else stages[0]


def _budget_that_holds(context: dict[str, Any], n_factors: int, runs: int) -> int:
    """Return a budget, from ``runs`` on, that holds the design planned for that budget."""
    while (needed := _stage_for(_strategy_for(context, n_factors, runs), context["goal"])["estimated_runs"]) > runs:
        runs = needed  # a larger budget can bring a larger design: 13 runs, and then 21, for nine factors
    return runs


def _planned_result(
    plan: dict[str, Any], context: dict[str, Any], n_factors: int, budget: int | None
) -> dict[str, Any]:
    """Return the design a plan has for the goal as a result, or no design when it needs more runs than ``budget``."""
    stage = _stage_for(plan, context["goal"])
    runs, total = stage["estimated_runs"], plan["total_estimated_runs"]
    whole = ", ".join(
        f"{s['stage_name'].lower()} {s['design_type']} ({s['estimated_runs']} runs)" for s in plan["stages"]
    )
    recommendation: dict[str, Any] = {"primary": stage["design_type"], "alternatives": []}
    if budget is not None and runs > budget:
        recommendation["primary"] = None
        recommendation["rationale"] = (
            f"The plan for this study has no design that fits {budget} runs: a budget of "
            f"{_budget_that_holds(context, n_factors, runs)} runs holds one. Raise the budget or study fewer factors."
        )
    else:
        kept = len(stage["factors"])
        of_these = f", for the {kept} factors it assumes the screening finds" if kept < n_factors else ""
        over = f", more than the budget of {budget}" if budget is not None and total > budget else ""
        recommendation["rationale"] = (
            f"The {stage['stage_name'].lower()} stage of the plan recommend_strategy gives{of_these}. The plan is "
            f"{total} runs in all{over}: {whole}."
        )
        recommendation["runs"] = runs
        recommendation["design_params"] = stage["design_params"]
    return {
        "type": "decision_rule",
        "id": "recommend_strategy",
        "description": "What recommend_strategy plans for this number of factors, goal and budget",
        "recommendation": recommendation,
        "explanation": stage["purpose"],
    }


def _select_for_context(graph: KnowledgeGraph, context: dict[str, Any], detail_level: str) -> list[dict[str, Any]]:
    """Return the rules a context meets whose design fits the budget, and the design ``recommend_strategy`` plans.

    Without a number of factors and a goal there is nothing to plan, and every rule the context meets is returned.
    The plan is left out where a rule that fits names another design: that rule answers. It answers alone when no
    rule fits, and for a hard-to-change factor, which no rule but its own allows for.
    """
    context = {key: value for key, value in context.items() if value is not None}
    n_factors = _whole(context, "n_factors")
    budget = _whole(context, "budget")
    goal = context.get("goal")
    rules = [rule for rule in graph.decision_rules if _match_all_conditions(rule.conditions, context)]
    if n_factors is None or goal not in ("screening", "optimization"):
        return [_rule_result(rule, detail_level) for rule in rules]
    limit = float("inf") if budget is None else budget
    if n_factors > _MOST_FACTORS:  # no plan: planning builds the designs
        rules = [rule for rule in rules if _runs_needed(rule.recommend["primary"], n_factors) <= limit]
        return [_rule_result(rule, detail_level, n_factors, budget) for rule in rules]

    split_plot = bool(context.get("has_hard_to_change"))
    fitting = [rule for rule in rules if not split_plot and _runs_needed(rule.recommend["primary"], n_factors) <= limit]
    # The planner has no input for a wish to see curvature, so a rule that asks for it goes before the others.
    fitting = [rule for rule in fitting if any(c["key"] == _CURVATURE for c in rule.conditions)] or fitting
    planned = _planned_result(_strategy_for(context, n_factors, budget), context, n_factors, budget)
    primary = planned["recommendation"]["primary"]
    if fitting:
        same = all(rule.recommend["primary"] == primary for rule in fitting)
        return [
            *(_rule_result(rule, detail_level, n_factors, budget) for rule in fitting),
            *([planned] if same else []),
        ]
    if primary is None:
        named = [option for rule in rules for option in rule.recommend.get("alternatives", [])]
        planned["recommendation"]["alternatives"] = [
            option for option in named if _runs_needed(option["design"], n_factors) <= limit
        ]
    agreeing = [rule for rule in rules if rule.recommend["primary"] == primary]
    return [*(_rule_result(rule, detail_level, n_factors, budget) for rule in agreeing), planned]


def query_design_selection(
    graph: KnowledgeGraph,
    query: str,
    context: dict[str, Any] | None,
    detail_level: str,
) -> list[dict[str, Any]]:
    """Return the design for a context, as ``recommend_strategy`` plans it, or else the design types a query finds.

    With ``n_factors`` and a ``goal`` in *context*, no result has a design that needs more runs than the ``budget``:
    the rules that fit answer, and the plan where there is none. ``recommendation["primary"]`` is None when none fits.
    """
    results = _select_for_context(graph, context, detail_level) if context else []

    # If no context matches or no context provided, fall back to keyword search
    if not results and query:
        keyword_hits = _keyword_search(graph, query)
        for node_type, node_id, _score in keyword_hits[:5]:
            if node_type == "design_type" and node_id in graph.design_types:
                dt = graph.design_types[node_id]
                results.append(
                    {
                        "type": "design_type",
                        "id": dt.id,
                        "display_name": dt.display_name,
                        "description": _extract_detail(dt.description, detail_level),
                        "suitable_for": dt.suitable_for,
                        "properties": dt.properties,
                        "min_runs": dt.min_runs,
                    }
                )

    return results


def query_design_properties(
    graph: KnowledgeGraph,
    query: str,
    detail_level: str,
) -> list[dict[str, Any]]:
    """Return concepts and design types matching design property queries."""
    results: list[dict[str, Any]] = []

    # Check concepts with topic == design_properties
    for concept_id in graph.topic_index.get("design_properties", []):
        concept = graph.concepts.get(concept_id)
        if concept:
            results.append(
                {
                    "type": "concept",
                    "id": concept.id,
                    "title": concept.title,
                    "content": _extract_detail(concept.content, detail_level),
                    "related_to": concept.related_to,
                }
            )

    # Narrow down via keyword search if a query is provided
    if query:
        keyword_hits = _keyword_search(graph, query)
        hit_ids = {nid for _, nid, _ in keyword_hits[:10]}
        results = [r for r in results if r["id"] in hit_ids] or results

    return results


def query_troubleshooting(
    graph: KnowledgeGraph,
    query: str,
    detail_level: str,
) -> list[dict[str, Any]]:
    """Return diagnostic patterns matching the query."""
    results: list[dict[str, Any]] = []

    if query:
        keyword_hits = _keyword_search(graph, query)
        seen = set()
        for node_type, node_id, _score in keyword_hits:
            if node_type == "diagnostic" and node_id not in seen:
                seen.add(node_id)
                diag = graph.diagnostics[node_id]
                remedies = [r for r in diag.remedies if detail_level == "expert" or r.get("detail", "") != ""]
                results.append(
                    {
                        "type": "diagnostic",
                        "id": diag.id,
                        "display_name": diag.display_name,
                        "visual_pattern": diag.visual_pattern,
                        "indicates": diag.indicates,
                        "remedies": remedies,
                        "severity": diag.severity,
                    }
                )
    else:
        # No query: return all diagnostics
        results.extend(
            {
                "type": "diagnostic",
                "id": diag.id,
                "display_name": diag.display_name,
                "visual_pattern": diag.visual_pattern,
                "indicates": diag.indicates,
                "remedies": diag.remedies,
                "severity": diag.severity,
            }
            for diag in graph.diagnostics.values()
        )

    return results


def query_statistical_concepts(
    graph: KnowledgeGraph,
    query: str,
    detail_level: str,
) -> list[dict[str, Any]]:
    """Return concept definitions matching the query."""
    results: list[dict[str, Any]] = []

    if query:
        keyword_hits = _keyword_search(graph, query)
        seen = set()
        for node_type, node_id, _score in keyword_hits:
            if node_type == "concept" and node_id not in seen:
                seen.add(node_id)
                concept = graph.concepts[node_id]
                results.append(
                    {
                        "type": "concept",
                        "id": concept.id,
                        "title": concept.title,
                        "content": _extract_detail(concept.content, detail_level),
                        "related_to": concept.related_to,
                    }
                )
    else:
        results.extend(
            {
                "type": "concept",
                "id": concept.id,
                "title": concept.title,
                "content": _extract_detail(concept.content, detail_level),
                "related_to": concept.related_to,
            }
            for concept in graph.concepts.values()
        )

    return results


def query_design_types(
    graph: KnowledgeGraph,
    query: str,
    detail_level: str,
) -> list[dict[str, Any]]:
    """Return design type entries matching the query."""
    results: list[dict[str, Any]] = []

    if query:
        keyword_hits = _keyword_search(graph, query)
        seen = set()
        for node_type, node_id, _score in keyword_hits:
            if node_type == "design_type" and node_id not in seen:
                seen.add(node_id)
                dt = graph.design_types[node_id]
                results.append(_format_design_type(dt, detail_level))
    else:
        results.extend(_format_design_type(dt, detail_level) for dt in graph.design_types.values())

    return results


def _format_design_type(dt: DesignTypeNode, detail_level: str) -> dict[str, Any]:
    """Format a DesignTypeNode into a result dict."""
    return {
        "type": "design_type",
        "id": dt.id,
        "display_name": dt.display_name,
        "category": dt.category,
        "description": _extract_detail(dt.description, detail_level),
        "suitable_for": dt.suitable_for,
        "properties": dt.properties,
        "min_runs": dt.min_runs,
        "supports_models": dt.supports_models,
        "advantages": dt.advantages,
        "disadvantages": dt.disadvantages,
        "common_misconceptions": dt.common_misconceptions,
        "references": dt.references,
    }


def _topic_hits(graph: KnowledgeGraph, query: str, topic: str) -> list[tuple[str, str]]:
    """Return the (node_type, node_id) pairs of ``topic``: those matching ``query``, or all without one."""
    allowed = set(graph.topic_index.get(topic, []))
    if query:
        return [(node_type, node_id) for node_type, node_id, _ in _keyword_search(graph, query) if node_id in allowed]
    collections: list[tuple[str, dict[str, Any]]] = [
        ("design_type", graph.design_types),
        ("concept", graph.concepts),
        ("diagnostic", graph.diagnostics),
    ]
    return [(node_type, node_id) for node_type, nodes in collections for node_id in nodes if node_id in allowed]


def query_generic(
    graph: KnowledgeGraph,
    query: str,
    detail_level: str,
    topic: str = "",
) -> list[dict[str, Any]]:
    """Keyword search across all node types, restricted to the nodes of ``topic`` when one is given.

    With a topic and no query, every node of the topic is returned.
    """
    results: list[dict[str, Any]] = []
    if topic:
        hits = _topic_hits(graph, query, topic)
    else:
        hits = [(node_type, node_id) for node_type, node_id, _ in _keyword_search(graph, query)]

    # Each (node_type, node_id) pair occurs once: the keyword search scores a dict keyed
    # by the pair, and the topic collections are dicts keyed by id, one per node type.
    for node_type, node_id in hits[:10]:
        if node_type == "design_type":
            dt = graph.design_types[node_id]
            results.append(
                {
                    "type": "design_type",
                    "id": dt.id,
                    "display_name": dt.display_name,
                    "description": _extract_detail(dt.description, detail_level),
                }
            )
        elif node_type == "concept":
            concept = graph.concepts[node_id]
            results.append(
                {
                    "type": "concept",
                    "id": concept.id,
                    "title": concept.title,
                    "content": _extract_detail(concept.content, detail_level),
                }
            )
        else:  # "diagnostic": the keyword index and the topic collections hold no other node type
            diag = graph.diagnostics[node_id]
            results.append(
                {
                    "type": "diagnostic",
                    "id": diag.id,
                    "display_name": diag.display_name,
                    "visual_pattern": diag.visual_pattern,
                }
            )

    return results
