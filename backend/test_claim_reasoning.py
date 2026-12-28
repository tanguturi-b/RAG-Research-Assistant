"""Regression tests for claim-level reasoning, research gap verification, and dataset roles."""

from __future__ import annotations

import json

import numpy as np

from backend.paper_comparison_service import (
    NOT_FOUND_TEXT,
    PaperComparisonService,
    _find_one_sided_technical_terms,
    _gap_contradicted_by_limitations,
)
from backend.vector_store import VectorStore


def _embed(texts):
    rows = []
    for text in texts:
        low = text.lower()
        vec = np.array(
            [
                float("bias" in low or "factual" in low or "external" in low or "wikipedia" in low) + 0.1,
                float("reflection" in low or "critic" in low or "token" in low) + 0.1,
                float("dataset" in low or "training" in low or "evaluation" in low) + 0.1,
                float("latency" in low or "hardware" in low or "cpu" in low) + 0.1,
            ],
            dtype=np.float32,
        )
        vec /= np.linalg.norm(vec)
        rows.append(vec)
    return np.vstack(rows)


def _real_pair_env():
    docs = {
        "self-rag": {
            "document_id": "self-rag",
            "filename": "self-rag.pdf",
            "status": "completed",
            "total_pages": 30,
            "total_chunks": 3,
        },
        "rag-orig": {
            "document_id": "rag-orig",
            "filename": "rag_original.pdf",
            "status": "completed",
            "total_pages": 16,
            "total_chunks": 3,
        },
    }
    chunks_by_doc = {
        "self-rag": [
            {
                "document_id": "self-rag",
                "document_name": "self-rag.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "ABSTRACT: SELF-RAG trains a single language model with reflection tokens to improve factuality using adaptive retrieval.",
            },
            {
                "document_id": "self-rag",
                "document_name": "self-rag.pdf",
                "page_number": 5,
                "chunk_index": 1,
                "text": "Training objective predicts target output and reflection tokens using critic data on Natural Questions.",
            },
            {
                "document_id": "self-rag",
                "document_name": "self-rag.pdf",
                "page_number": 17,
                "chunk_index": 2,
                "text": "Limitation: reflection tokens require token probabilities unavailable in black-box proprietary LM APIs.",
            },
        ],
        "rag-orig": [
            {
                "document_id": "rag-orig",
                "document_name": "rag_original.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "Abstract: RAG combines pre-trained parametric and non-parametric memory for knowledge-intensive NLP tasks.",
            },
            {
                "document_id": "rag-orig",
                "document_name": "rag_original.pdf",
                "page_number": 6,
                "chunk_index": 1,
                "text": "Table 2: Generation and classification Test Scores on MS-MARCO, FEVER-3, and FEVER-2 evaluation benchmarks.",
            },
            {
                "document_id": "rag-orig",
                "document_name": "rag_original.pdf",
                "page_number": 10,
                "chunk_index": 2,
                "text": "Wikipedia, or any potential external knowledge source, will probably never be entirely factual and completely devoid of bias.",
            },
        ],
    }
    store = VectorStore(dimension=4)
    for chunks in chunks_by_doc.values():
        store.add_chunks(chunks, _embed([c["text"] for c in chunks]))
    return docs, chunks_by_doc, store


class FixedLLM:
    def __init__(self, *, synthesis_payload, audit_payload=None, eval_breakdown=None):
        self.synthesis_payload = synthesis_payload
        self.audit_payload = audit_payload or {
            "similarity_verdicts": [],
            "gap_verdicts": [],
            "conflict_verdicts": [],
        }
        self.eval_breakdown = eval_breakdown

    def generate(self, prompt: str, *, response_format=None, options=None) -> str:
        if prompt.startswith("Extract factual information about paper P1"):
            return json.dumps(
                {
                    "summary": {"text": "SELF-RAG uses reflection tokens to improve factuality.", "source_ids": ["P1-S1"]},
                    "research_problem": {"text": "Improve factuality in language models.", "source_ids": ["P1-S1"]},
                    "methodology": {"text": "Adaptive retrieval with reflection tokens.", "source_ids": ["P1-S1"]},
                    "algorithms_techniques": {"text": "Predict target output and reflection tokens.", "source_ids": ["P1-S2"]},
                }
            )
        if prompt.startswith("Extract factual information about paper P2"):
            return json.dumps(
                {
                    "summary": {"text": "RAG combines parametric and non-parametric memory for factuality.", "source_ids": ["P2-S1"]},
                    "research_problem": {"text": "Knowledge-intensive NLP tasks and factuality.", "source_ids": ["P2-S1"]},
                    "methodology": {"text": "Combines parametric and non-parametric memory.", "source_ids": ["P2-S1"]},
                    "algorithms_techniques": {"text": "Not found in provided passages.", "source_ids": []},
                }
            )
        if prompt.startswith("Extract evaluation, results, limitations, and future work for paper P1"):
            return json.dumps(
                {
                    "datasets": {"text": "Natural Questions used for training critic data.", "source_ids": ["P1-S2"]},
                    "dataset_breakdown": self.eval_breakdown or {
                        "training": {"text": "Natural Questions critic data.", "source_ids": ["P1-S2"]},
                        "validation": {"text": NOT_FOUND_TEXT, "source_ids": []},
                        "evaluation": {"text": NOT_FOUND_TEXT, "source_ids": []},
                        "benchmarks_metrics": {"text": NOT_FOUND_TEXT, "source_ids": []},
                        "unclear_role": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    },
                    "experimental_setup": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    "results_findings": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    "limitations": {"text": "Reflection tokens require token probabilities unavailable in black-box APIs.", "source_ids": ["P1-S3"]},
                    "future_work": {"text": NOT_FOUND_TEXT, "source_ids": []},
                }
            )
        if prompt.startswith("Extract evaluation, results, limitations, and future work for paper P2"):
            return json.dumps(
                {
                    "datasets": {"text": "MS-MARCO, FEVER-3, FEVER-2 test scores.", "source_ids": ["P2-S2"]},
                    "dataset_breakdown": {
                        "training": {"text": NOT_FOUND_TEXT, "source_ids": []},
                        "validation": {"text": NOT_FOUND_TEXT, "source_ids": []},
                        "evaluation": {"text": "MS-MARCO, FEVER-3, FEVER-2.", "source_ids": ["P2-S2"]},
                        "benchmarks_metrics": {"text": "Table 2 test scores.", "source_ids": ["P2-S2"]},
                        "unclear_role": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    },
                    "experimental_setup": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    "results_findings": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    "limitations": {"text": "Wikipedia or any external knowledge source is never entirely factual or devoid of bias.", "source_ids": ["P2-S3"]},
                    "future_work": {"text": NOT_FOUND_TEXT, "source_ids": []},
                }
            )
        if prompt.startswith("You are a strict scientific fact-checker"):
            return json.dumps(self.audit_payload)
        return json.dumps(self.synthesis_payload)


def _run(synthesis_payload, audit_payload=None):
    docs, chunks_by_doc, store = _real_pair_env()
    svc = PaperComparisonService(
        get_document=lambda did: docs.get(did),
        get_chunks_for_document=lambda did: chunks_by_doc.get(did, []),
        vector_store_getter=lambda: store,
        embedding_function=_embed,
        llm_client_getter=lambda: FixedLLM(
            synthesis_payload=synthesis_payload,
            audit_payload=audit_payload,
        ),
    )
    return svc.compare_papers(["self-rag", "rag-orig"])


def test_reflection_tokens_similarity_rejected_and_factual_goal_kept():
    result = _run(
        {
            "similarities": [
                {
                    "category": "shared_algorithm_or_technique",
                    "statement": (
                        "The models are trained to predict the target output as well as reflection tokens, "
                        "and both papers use a combination of pre-trained parametric and non-parametric memory."
                    ),
                    "source_ids": ["P1-S2", "P2-S1"],
                },
                {
                    "category": "shared_research_objective",
                    "statement": "Both papers aim to improve factuality in language models.",
                    "source_ids": ["P1-S1", "P2-S1"],
                },
            ],
            "differences": [],
            "conflicts": [],
            "research_gaps": [],
            "future_opportunities": [],
        }
    )

    sims = result["synthesis"]["similarities"]
    assert len(sims) == 1
    assert sims[0]["category"] == "shared_research_objective"
    assert sims[0]["category_label"] == "Shared research objective"
    assert [c["page_number"] for c in sims[0]["citations"]] == [1, 1]
    assert any(
        "reflection" in r["reason"].lower()
        for r in result["synthesis"]["rejected_claims"]
        if r["type"] == "similarity"
    )


def test_identical_architecture_overclaim_rejected():
    result = _run(
        {
            "similarities": [
                {
                    "category": "shared_methodology",
                    "statement": "Both papers share the identical architecture because both use parametric and non-parametric memory.",
                    "source_ids": ["P1-S1", "P2-S1"],
                }
            ],
            "differences": [],
            "conflicts": [],
            "research_gaps": [],
            "future_opportunities": [],
        }
    )
    assert result["synthesis"]["similarities"] == []
    assert any("architecture" in r["reason"].lower() for r in result["synthesis"]["rejected_claims"])


def test_acknowledged_bias_limitation_cannot_be_reported_as_unaddressed_gap():
    result = _run(
        {
            "similarities": [],
            "differences": [],
            "conflicts": [],
            "research_gaps": [
                {
                    "statement": "Neither paper addresses the potential bias and lack of factual accuracy in external knowledge sources.",
                    "papers_cover": "Both evaluate on QA tasks.",
                    "unaddressed_aspect": "Bias and factual accuracy in external knowledge sources.",
                    "source_ids": ["P1-S3", "P2-S3"],
                }
            ],
            "future_opportunities": [],
        }
    )
    assert result["synthesis"]["research_gaps"] == []
    assert any(
        r["type"] == "research_gap" and "p2" in r["reason"].lower()
        for r in result["synthesis"]["rejected_claims"]
    )
    # Acknowledged limitations remain preserved separately with page citations!
    ack = result["synthesis"]["acknowledged_limitations"]
    assert len(ack) == 2
    assert any(a["paper_label"] == "P2" and a["citations"][0]["page_number"] == 10 for a in ack)


def test_dataset_roles_separated_between_training_and_evaluation():
    result = _run(
        {"similarities": [], "differences": [], "conflicts": [], "research_gaps": [], "future_opportunities": []}
    )
    p1_roles = result["papers"][0]["dataset_breakdown"]
    p2_roles = result["papers"][1]["dataset_breakdown"]

    assert p1_roles["training"]["found"] is True
    assert p1_roles["training"]["citations"][0]["page_number"] == 5
    assert p1_roles["evaluation"]["found"] is False

    assert p2_roles["evaluation"]["found"] is True
    assert p2_roles["evaluation"]["citations"][0]["page_number"] == 6
    assert p2_roles["training"]["found"] is False


def test_difference_rejected_when_mislabeled_as_conflict_by_auditor():
    result = _run(
        {
            "similarities": [],
            "differences": [
                {
                    "category": "dataset_difference",
                    "aspect": "Datasets",
                    "statement": "P1 uses Natural Questions while P2 evaluates on MS-MARCO.",
                    "source_ids": ["P1-S2", "P2-S2"],
                }
            ],
            "conflicts": [
                {
                    "topic": "Dataset choice",
                    "statement": "P1 and P2 disagree on datasets.",
                    "positions": [
                        {"paper_label": "P1", "claim": "Uses Natural Questions.", "source_ids": ["P1-S2"]},
                        {"paper_label": "P2", "claim": "Uses MS-MARCO.", "source_ids": ["P2-S2"]},
                    ],
                }
            ],
            "research_gaps": [],
            "future_opportunities": [],
        },
        audit_payload={
            "similarity_verdicts": [],
            "gap_verdicts": [],
            "conflict_verdicts": [
                {"id": "C1", "genuine_contradiction": False, "reason": "Different datasets, not contradictory claims."}
            ],
        },
    )
    assert result["synthesis"]["conflicts"] == []
    assert len(result["synthesis"]["differences"]) == 1
    assert result["synthesis"]["differences"][0]["category"] == "dataset_difference"


def test_zero_gaps_allowed_and_helper_checks_work():
    result = _run(
        {"similarities": [], "differences": [], "conflicts": [], "research_gaps": [], "future_opportunities": []}
    )
    assert result["synthesis"]["research_gaps"] == []

    # Direct helper checks.
    one_sided = _find_one_sided_technical_terms(
        "Both models use reflection tokens.",
        ["P1", "P2"],
        {"P1": "self-rag uses reflection token prediction", "P2": "rag combines parametric memory"},
    )
    assert any("reflection" in t[0].lower() and t[1] == "P1" for t in one_sided)

    # Generic RAG objective wording must not trigger a false-positive one-sided bigram.
    rag_obj = _find_one_sided_technical_terms(
        "Both papers aim to improve the accuracy of large language models through retrieval-augmented generation.",
        ["P1", "P2"],
        {"P1": "self-rag improves factual accuracy via retrieval", "P2": "rag for knowledge-intensive nlp tasks"},
    )
    assert rag_obj == []

    contradicted, reason = _gap_contradicted_by_limitations(
        {"statement": "Neither paper discusses bias in external sources", "unaddressed_aspect": "external knowledge bias"},
        [{"paper_label": "P2", "filename": "rag_original.pdf", "extracted_facts": {"limitations": {"found": True, "text": "external knowledge source bias and factual errors"}}}],
        _embed,
    )
    assert contradicted is True
    assert reason
