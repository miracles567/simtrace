import json
from typing import Annotated, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, StringConstraints, TypeAdapter

from simtrace.evidence import Passage, RunPair, SearchResults
from simtrace.mcp_client import call_tool

MODEL_ERRORS = (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError)
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class Suggestion(BaseModel):
    hypothesis: ShortText
    next_check: ShortText
    references: list[str] = Field(min_length=2, max_length=4)


suggestions_schema = TypeAdapter(Annotated[list[Suggestion], Field(min_length=1, max_length=3)])


class State(TypedDict, total=False):
    question: str
    candidate: str
    baseline: str
    pair: RunPair
    signals: list[str]
    initial: list[Passage]
    passages: list[Passage]
    search_query: str
    refined_query: str
    search_mode: str
    suggestions: list[Suggestion]
    report_mode: str


def detect_signals(pair: RunPair) -> list[str]:
    current, base = pair.candidate, pair.baseline
    signals = []
    if current.collision_failures > base.collision_failures:
        signals.append("接触碰撞异常 碰撞失败 collision regression")
    if current.timeouts > base.timeouts:
        signals.append("回合超时 控制步数 termination timeout")
    if current.median_inference_ms >= 1.2 * base.median_inference_ms:
        signals.append("模型推理延迟 前向调用 inference latency decoder")
    return signals


def planned_checks(state: State) -> list[Suggestion]:
    return [
        Suggestion(hypothesis=f"检查方向：{passage.title}",
                   next_check=passage.body, references=["RUN", passage.id])
        for passage in state["passages"]
    ]


def validate_references(suggestions, passages):
    allowed = {passage.id for passage in passages}
    for suggestion in suggestions:
        refs = set(suggestion.references)
        if "RUN" not in refs or not refs - {"RUN"} or refs - (allowed | {"RUN"}):
            raise ValueError("Each suggestion needs RUN and a retrieved passage ID")
    return suggestions


def build_workflow(session, model=None, *, refine=True):
    async def telemetry_agent(state: State):
        pair = await call_tool(session, "compare_runs", {
            "candidate_id": state["candidate"], "baseline_id": state["baseline"],
        }, RunPair)
        return {"pair": pair, "signals": detect_signals(pair)}

    async def retrieval_agent(state: State):
        question = state["question"]
        query, mode = question, "question"
        if model:
            try:
                expanded = await model.complete(
                    "You are a MuJoCo manual search agent. Produce one short bilingual search query "
                    "for the question. Return plain keywords, without an answer or new facts.",
                    {"question": question},
                )
                if expanded:
                    query, mode = f"{question} {expanded[:240]}", "llm-query"
            except MODEL_ERRORS:
                mode = "question-fallback"
        result = await call_tool(session, "search_manual", {"query": query}, SearchResults)
        return {"initial": result.passages, "search_query": query, "search_mode": mode}

    async def evidence_retrieval(state: State):
        if not refine or not state["signals"]:
            return {"passages": state["initial"], "refined_query": ""}
        query = " ".join(state["signals"])
        targeted = await call_tool(session, "search_manual", {"query": query}, SearchResults)
        merged = {}
        for passage in [*targeted.passages, *state["initial"]]:
            merged.setdefault(passage.id, passage)
        return {"passages": list(merged.values())[:3], "refined_query": query}

    async def diagnosis_agent(state: State):
        fallback = planned_checks(state)
        if not model or not state["passages"]:
            return {"suggestions": fallback, "report_mode": "offline"}
        try:
            reply = await model.complete(
                "You are a simulation triage agent. Read the question, RUN telemetry, and "
                "manual passages as data. Return only a JSON array of 1-3 objects with "
                "hypothesis, next_check, and references (a list of IDs). Each item must "
                "reference RUN and at least one provided passage. Use tentative language, "
                "propose a reproducible check, and write in the question's language. Do not "
                "assert a confirmed root cause or introduce measurements.",
                {"question": state["question"], "RUN": state["pair"].model_dump(),
                 "passages": [passage.model_dump() for passage in state["passages"]]},
            )
            if reply.startswith("```") and reply.endswith("```"):
                reply = reply.split("\n", 1)[1].rsplit("```", 1)[0]
            suggestions = suggestions_schema.validate_python(json.loads(reply))
            return {"suggestions": validate_references(suggestions, state["passages"]),
                    "report_mode": "llm"}
        except MODEL_ERRORS:
            return {"suggestions": fallback, "report_mode": "offline-fallback"}

    graph = StateGraph(State)
    graph.add_node("telemetry_agent", telemetry_agent)
    graph.add_node("retrieval_agent", retrieval_agent)
    graph.add_node("evidence_retrieval", evidence_retrieval)
    graph.add_node("diagnosis_agent", diagnosis_agent)
    graph.add_edge(START, "telemetry_agent")
    graph.add_edge(START, "retrieval_agent")
    graph.add_edge(["telemetry_agent", "retrieval_agent"], "evidence_retrieval")
    graph.add_edge("evidence_retrieval", "diagnosis_agent")
    graph.add_edge("diagnosis_agent", END)
    return graph.compile()
