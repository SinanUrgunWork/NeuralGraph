"""
src/agents/orchestrator.py
---------------------------
LangGraph-based multi-agent state machine.

AGENT PIPELINE:
    plan → retrieve → reason → critique
                         ↑         |
                         |   confidence < 0.7 and iter < 2
                         └─────────┘
                               |
                         confidence >= 0.7 or iter == 2
                               |
                           finalize → END

STATE MACHINE ADVANTAGES:
    - Each node can be tested independently
    - Retry logic is explicit and observable
    - Adding a new node requires just one function + a few lines
    - LangGraph tracks state, making debugging easy
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.agents.base_agent import BaseAgent
from src.agents.critic import CriticAgent
from src.agents.planner import PlannerAgent
from src.logger import get_logger
from src.retrieval.hybrid_rag import HybridGraphRAG
from src.settings import load_config

log = get_logger(__name__)

REASONER_SYSTEM_PROMPT = """You are an expert AI research assistant.

Your task: Answer the given question based ONLY on the provided context documents.

Rules:
- Use ONLY information from the context — do not add external knowledge
- If the context doesn't contain enough information, say so explicitly
- Cite sources with [1], [2], etc. matching the context item numbers
- Be precise, clear, and comprehensive
- Typical response length: 2-4 paragraphs
"""


class AgentState(TypedDict):
    """
    LangGraph state: data shared across all nodes.
    Each node receives this dict, updates it, and returns it.
    """
    question: str
    sub_queries: list[str]
    retrieved_context: str        # output of format_context_for_llm
    retrieval_result: dict        # raw retrieval data
    draft_answer: str
    critique: dict
    final_answer: str
    iteration: int
    mode: str                     # "hybrid" | "vector_only"


class ResearchOrchestrator:
    """
    Class that manages the 4-agent pipeline.

    USAGE:
        rag = HybridGraphRAG()
        orchestrator = ResearchOrchestrator(rag=rag)
        answer = orchestrator.run("What is a Transformer?")
    """

    def __init__(self, rag: HybridGraphRAG | None = None):
        config = load_config()
        agent_cfg = config.get("agents", {})

        self.planner = PlannerAgent()
        self.critic = CriticAgent()
        self.reasoner = BaseAgent(
            model=agent_cfg.get("reasoner_model", "gpt-4o"),
            system_prompt=REASONER_SYSTEM_PROMPT,
            temperature=0.0,
        )
        self.rag = rag or HybridGraphRAG()

        self.max_iterations: int = agent_cfg.get("max_iterations", 2)
        self.confidence_threshold: float = agent_cfg.get("confidence_threshold", 0.7)

        # Compile the graph
        self.graph = self._build_graph()
        log.info(
            "orchestrator_init",
            max_iterations=self.max_iterations,
            confidence_threshold=self.confidence_threshold,
        )

    # ── Node functions ────────────────────────────────────────────

    def _plan(self, state: AgentState) -> AgentState:
        """
        Node 1: Planner
        Breaks the question into 2-4 sub-queries.
        """
        log.info("node_plan_start", question=state["question"][:80])
        sub_queries = self.planner.plan(state["question"])
        return {**state, "sub_queries": sub_queries}

    def _retrieve(self, state: AgentState) -> AgentState:
        """
        Node 2: Retriever
        Runs hybrid RAG for each sub-query and merges the contexts.
        """
        log.info("node_retrieve_start", sub_query_count=len(state["sub_queries"]))
        mode = state.get("mode", "hybrid")

        all_context_parts = []
        combined_result = {"vector_count": 0, "graph_expansion_count": 0}

        for query in state["sub_queries"]:
            result, formatted = self.rag.retrieve_and_format(query, mode=mode)
            all_context_parts.append(formatted)
            combined_result["vector_count"] += result["vector_count"]
            combined_result["graph_expansion_count"] += result["graph_expansion_count"]

        combined_context = "\n\n══════════════════════\n\n".join(all_context_parts)

        return {
            **state,
            "retrieved_context": combined_context,
            "retrieval_result": combined_result,
        }

    def _reason(self, state: AgentState) -> AgentState:
        """
        Node 3: Reasoner
        Uses the context to generate an answer to the main question.
        """
        log.info("node_reason_start", iteration=state.get("iteration", 0))
        answer = self.reasoner.call(
            user_message=state["question"],
            context=state["retrieved_context"],
        )
        return {**state, "draft_answer": answer}

    def _critique(self, state: AgentState) -> AgentState:
        """
        Node 4: Critic
        Evaluates the answer and assigns a confidence score.
        """
        log.info("node_critique_start")
        critique = self.critic.critique(
            question=state["question"],
            context=state["retrieved_context"],
            answer=state["draft_answer"],
        )
        new_iteration = state.get("iteration", 0) + 1
        return {**state, "critique": critique, "iteration": new_iteration}

    def _finalize(self, state: AgentState) -> AgentState:
        """
        Node 5: Finalize
        Marks the draft answer as the final answer.
        """
        log.info(
            "node_finalize",
            confidence=state["critique"].get("confidence"),
            iterations=state["iteration"],
        )
        return {**state, "final_answer": state["draft_answer"]}

    def _should_retry(self, state: AgentState) -> str:
        """
        Conditional edge: retry or done?

        DECISION LOGIC:
            - confidence < threshold AND iter < max → retry (retrieve → reason → critique again)
            - confidence >= threshold OR iter >= max → done (finalize)
        """
        confidence = state["critique"].get("confidence", 1.0)
        iteration = state.get("iteration", 0)

        if confidence < self.confidence_threshold and iteration < self.max_iterations:
            log.info(
                "retry_decision",
                confidence=confidence,
                iteration=iteration,
                reason=f"confidence {confidence:.2f} < threshold {self.confidence_threshold}",
            )
            return "retry"

        log.info(
            "done_decision",
            confidence=confidence,
            iteration=iteration,
        )
        return "done"

    # ── Graph construction ────────────────────────────────────────

    def _build_graph(self) -> object:
        """
        Defines and compiles the LangGraph StateGraph.

        Nodes: plan, retrieve, reason, critique, finalize
        Edges: transitions between nodes
        Conditional edge: retry or done after critique?
        """
        g = StateGraph(AgentState)

        g.add_node("plan", self._plan)
        g.add_node("retrieve", self._retrieve)
        g.add_node("reason", self._reason)
        g.add_node("critique", self._critique)
        g.add_node("finalize", self._finalize)

        g.set_entry_point("plan")

        # Fixed edges
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "reason")
        g.add_edge("reason", "critique")
        g.add_edge("finalize", END)

        # Conditional edge: critique → retry(retrieve) or done(finalize)
        g.add_conditional_edges(
            "critique",
            self._should_retry,
            {
                "retry": "retrieve",    # Low confidence → retrieve again
                "done": "finalize",     # Sufficient confidence → finish
            },
        )

        return g.compile()

    def run(self, question: str, mode: str = "hybrid") -> dict:
        """
        Runs the pipeline.

        Args:
            question: User's question
            mode: "hybrid" | "vector_only"

        Returns:
            {
                "final_answer": str,
                "confidence": float,
                "iterations": int,
                "retrieval_stats": dict,
            }
        """
        initial_state: AgentState = {
            "question": question,
            "sub_queries": [],
            "retrieved_context": "",
            "retrieval_result": {},
            "draft_answer": "",
            "critique": {},
            "final_answer": "",
            "iteration": 0,
            "mode": mode,
        }

        result = self.graph.invoke(initial_state)

        return {
            "final_answer": result["final_answer"],
            "confidence": result["critique"].get("confidence", 0.0),
            "iterations": result["iteration"],
            "faithful": result["critique"].get("faithful", True),
            "retrieval_stats": result["retrieval_result"],
        }
