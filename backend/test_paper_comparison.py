"""Tests for multi-paper research comparison quality, evidence retrieval, citations, and reliability."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main_module
from backend.paper_comparison_service import (
    EXTRACTION_FAILED_TEXT,
    NOT_FOUND_TEXT,
    ComparisonConflictError,
    ComparisonNotFoundError,
    ComparisonValidationError,
    PaperComparisonService,
    _citation_supports_finding,
    _extract_json_object,
    _is_garbled_chunk,
    _is_low_value_header_chunk,
    _is_reference_or_bibliography_chunk,
    _valid_page_number,
)
from backend.vector_store import VectorStore


@pytest.fixture(autouse=True)
def reset_rate_limits():
    main_module.rate_limiter.reset()
    yield
    main_module.rate_limiter.reset()


def _fake_embed(texts):
    rows = []
    for text in texts:
        low = text.lower()
        vec = np.array(
            [
                float("method" in low or "framework" in low or "rag" in low or "abstract" in low) + 0.05,
                float("dataset" in low or "benchmark" in low or "popqa" in low) + 0.05,
                float("result" in low or "accuracy" in low or "score" in low) + 0.05,
                float("limitation" in low or "weakness" in low or "future" in low or "latency" in low) + 0.05,
                float("multilingual" in low or "cross-lingual" in low) + 0.05,
            ],
            dtype=np.float32,
        )
        vec /= np.linalg.norm(vec)
        rows.append(vec)
    return np.vstack(rows)


def _make_sample_env(num_docs: int = 6, *, long_doc_id: str | None = None):
    docs = {}
    chunks_by_doc = {}
    store = VectorStore(dimension=5)

    for idx in range(1, num_docs + 1):
        doc_id = f"doc-{idx}"
        docs[doc_id] = {
            "document_id": doc_id,
            "filename": f"paper_{idx}.pdf",
            "status": "completed",
            "total_pages": 25 if doc_id == long_doc_id else 4,
            "total_chunks": 20 if doc_id == long_doc_id else 3,
        }
        if doc_id == long_doc_id:
            chunks = [
                {
                    "document_id": doc_id,
                    "document_name": f"paper_{idx}.pdf",
                    "page_number": page,
                    "chunk_index": 0,
                    "text": (
                        f"Paper {idx} page {page} method framework dataset PopQA benchmark "
                        f"results accuracy {page}% limitation latency future work direction. "
                        + ("analysis evidence detail " * 50)
                    ),
                }
                for page in range(1, 21)
            ]
        else:
            chunks = [
                {
                    "document_id": doc_id,
                    "document_name": f"paper_{idx}.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": (
                        f"Abstract: Paper {idx} addresses RAG hallucination using proposed framework F{idx} "
                        f"and dense retrieval techniques for knowledge-intensive NLP tasks."
                    ),
                },
                {
                    "document_id": doc_id,
                    "document_name": f"paper_{idx}.pdf",
                    "page_number": 2,
                    "chunk_index": 0,
                    "text": (
                        f"Experiments evaluate on dataset D{idx} and PopQA benchmark using baseline models. "
                        f"Results show accuracy {80 + idx}% improved over baseline."
                    ),
                },
                {
                    "document_id": doc_id,
                    "document_name": f"paper_{idx}.pdf",
                    "page_number": 3,
                    "chunk_index": 0,
                    "text": (
                        f"Limitation: high latency and memory cost in framework F{idx}. "
                        f"Future work explores model distillation and faster indexing."
                    ),
                },
            ]
        chunks_by_doc[doc_id] = chunks
        store.add_chunks(chunks, _fake_embed([c["text"] for c in chunks]))

    return docs, chunks_by_doc, store


class ScriptedLLM:
    def __init__(self, responses=None, *, per_paper_fn=None, synthesis_payload=None):
        self.prompts = []
        self.schemas = []
        self._responses = list(responses or [])
        self._per_paper_fn = per_paper_fn
        self._synthesis_payload = synthesis_payload

    def generate(self, prompt: str, *, response_format=None, options=None) -> str:
        self.prompts.append(prompt)
        self.schemas.append(response_format)
        if self._responses:
            return self._responses.pop(0)
        if prompt.startswith("Extract factual information about paper "):
            label = prompt.split("Extract factual information about paper ", 1)[1].split(" ", 1)[0].strip()
            if self._per_paper_fn is not None:
                return json.dumps(self._per_paper_fn(label, "core", prompt))
            sid = f"{label}-S1"
            return json.dumps(
                {
                    "summary": {"text": f"Framework reduces RAG hallucination [{sid}].", "source_ids": [sid]},
                    "research_problem": {"text": f"Addresses RAG hallucination [{sid}].", "source_ids": [sid]},
                    "methodology": {"text": f"Uses proposed framework for retrieval [{sid}].", "source_ids": [sid]},
                    "algorithms_techniques": {"text": NOT_FOUND_TEXT, "source_ids": []},
                }
            )
        if prompt.startswith("Extract evaluation, results, limitations, and future work for paper "):
            label = prompt.split("for paper ", 1)[1].split(" ", 1)[0].strip()
            if self._per_paper_fn is not None:
                return json.dumps(self._per_paper_fn(label, "eval", prompt))
            sid = f"{label}-S2"
            sid_lim = f"{label}-S3"
            return json.dumps(
                {
                    "datasets": {"text": f"Evaluated on PopQA benchmark [{sid}].", "source_ids": [sid]},
                    "experimental_setup": {"text": NOT_FOUND_TEXT, "source_ids": []},
                    "results_findings": {"text": f"Accuracy improved over baseline [{sid}].", "source_ids": [sid]},
                    "limitations": {"text": f"High latency and memory cost [{sid_lim}].", "source_ids": [sid_lim]},
                    "future_work": {"text": f"Model distillation and faster indexing [{sid_lim}].", "source_ids": [sid_lim]},
                }
            )
        if prompt.startswith("Assess how each selected paper relates to this user research objective:"):
            return json.dumps(
                {
                    "most_relevant_papers": [
                        {"paper_label": "P1", "reason": "Addresses RAG hallucination.", "source_ids": ["P1-S1"]}
                    ],
                    "useful_methodologies": [
                        {"statement": "Grounded retrieval reduces hallucination.", "source_ids": ["P1-S1"]}
                    ],
                    "supporting_findings": [
                        {"statement": "Accuracy improved on PopQA.", "source_ids": ["P1-S2"]}
                    ],
                    "guiding_limitations_and_questions": [
                        {"statement": "Latency and memory cost need evaluation.", "source_ids": ["P2-S3"]}
                    ],
                }
            )
        if self._synthesis_payload is not None:
            return json.dumps(self._synthesis_payload)
        return json.dumps(
            {
                "similarities": [
                    {"statement": "Both address RAG hallucination.", "source_ids": ["P1-S1", "P2-S1"]}
                ],
                "differences": [
                    {"aspect": "Framework", "statement": "P1 and P2 use different retrieval frameworks.", "source_ids": ["P1-S1", "P2-S1"]}
                ],
                "conflicts": [],
                "research_gaps": [
                    {
                        "statement": "Among the selected papers, multilingual cross-lingual evaluation remains unaddressed.",
                        "papers_cover": "Both evaluate English QA on PopQA.",
                        "unaddressed_aspect": "Multilingual cross-lingual QA evaluation.",
                        "source_ids": ["P1-S2", "P2-S2"],
                    }
                ],
                "future_opportunities": [
                    {"statement": "Explore distillation and faster indexing.", "source_ids": ["P1-S3"]}
                ],
            }
        )


def _build_service(docs, chunks_by_doc, store, llm, *, max_papers=5, max_chars=4500, total_chars=18000):
    return PaperComparisonService(
        get_document=lambda doc_id: docs.get(doc_id),
        get_chunks_for_document=lambda doc_id: chunks_by_doc.get(doc_id, []),
        vector_store_getter=lambda: store,
        embedding_function=_fake_embed,
        llm_client_getter=lambda: llm,
        min_papers=2,
        max_papers=max_papers,
        max_chars_per_paper=max_chars,
        max_total_context_chars=total_chars,
    )


def test_noise_chunk_filters_and_page_validation():
    assert _is_low_value_header_chunk("Published as a conference paper at ICLR 2024")
    assert _is_reference_or_bibliography_chunk(
        "model for controllable generation. arXiv preprint arXiv:1909.05858, 2019. URL https://arxiv.org/abs/1909.05858"
    )
    assert _is_reference_or_bibliography_chunk(
        "[19] Kelvin Guu, Tatsunori B. Hashimoto, 2020. [20] Vladimir Karpukhin, 2020."
    )
    assert _is_garbled_chunk("T([) MIPS pθ GeneUaWoU¬Sѡ (PaUaPeWULc) MaUgin")
    assert _valid_page_number(None) is None
    assert _valid_page_number(0) is None
    assert _valid_page_number(True) is None
    assert _valid_page_number(7) == 7
    assert not _citation_supports_finding(
        "Reduces hallucinations in CPU-friendly RAG systems.",
        "Published as a conference paper at ICLR 2024",
    )
    assert _citation_supports_finding(
        "Evaluated on PopQA benchmark with accuracy gains.",
        "Experiments evaluate on PopQA benchmark with improved accuracy.",
    )


def test_compare_two_papers_isolates_objective_and_uses_json_schemas():
    docs, chunks_by_doc, store = _make_sample_env(2)
    llm = ScriptedLLM()
    svc = _build_service(docs, chunks_by_doc, store, llm)

    result = svc.compare_papers(["doc-1", "doc-2"], research_objective="CPU-friendly RAG")

    assert result["comparison_config"]["selected_count"] == 2
    assert result["synthesis_status"] == "ok"
    # 2 papers * (core + eval) + 1 synthesis + 1 claim audit + 1 objective = 7 focused structured calls.
    assert len(llm.prompts) == 7
    assert all(isinstance(schema, dict) and schema.get("type") == "object" for schema in llm.schemas)
    # User objective MUST NOT leak into factual extraction prompts!
    for prompt in llm.prompts[:4]:
        assert "CPU-friendly" not in prompt
    # Citations resolve to exact PDF page numbers (page 2 for datasets, page 3 for limitations).
    assert result["papers"][0]["extracted_facts"]["datasets"]["citations"][0]["page_number"] == 2
    assert result["papers"][0]["extracted_facts"]["limitations"]["citations"][0]["page_number"] == 3
    # Research gap carries structured coverage + unaddressed aspect.
    gap = result["synthesis"]["research_gaps"][0]
    assert gap["classification"] == "ai_inferred_gap"
    assert gap["papers_cover"]
    assert gap["unaddressed_aspect"]
    assert result["synthesis"]["objective_assessment"]["most_relevant_papers"][0]["paper_label"] == "P1"


def test_retrieval_skips_venue_header_and_references_and_covers_all_dims():
    docs = {
        "doc-1": {
            "document_id": "doc-1",
            "filename": "self-rag.pdf",
            "status": "completed",
            "total_pages": 12,
            "total_chunks": 6,
        }
    }
    chunks = [
        {"document_id": "doc-1", "document_name": "self-rag.pdf", "page_number": 1, "chunk_index": 0, "text": "Published as a conference paper at ICLR 2024"},
        {"document_id": "doc-1", "document_name": "self-rag.pdf", "page_number": 1, "chunk_index": 1, "text": "ABSTRACT: Large language models produce factual errors; SELF-RAG introduces adaptive retrieval and self-reflection to improve accuracy and citation precision."},
        {"document_id": "doc-1", "document_name": "self-rag.pdf", "page_number": 4, "chunk_index": 2, "text": "Methodology: critic model and generator trained with reflection tokens ISREL ISSUP ISUSE to decide when to retrieve passages and verify supported output."},
        {"document_id": "doc-1", "document_name": "self-rag.pdf", "page_number": 7, "chunk_index": 3, "text": "Datasets PopQA TriviaQA ASQA PubHealth ARC-Challenge. Experimental results show significant accuracy gains over standard retrieval-augmented generation baselines."},
        {"document_id": "doc-1", "document_name": "self-rag.pdf", "page_number": 9, "chunk_index": 4, "text": "Limitations: latency overhead from reflection and critique generation. Future work explores faster critique distillation and smaller backbone language models."},
        {"document_id": "doc-1", "document_name": "self-rag.pdf", "page_number": 11, "chunk_index": 5, "text": "model for controllable generation. arXiv preprint arXiv:1909.05858, 2019. URL https://arxiv.org/abs/1909.05858"},
    ]
    store = VectorStore(dimension=5)
    store.add_chunks(chunks, _fake_embed([c["text"] for c in chunks]))
    svc = _build_service(docs, {"doc-1": chunks}, store, ScriptedLLM())
    probe_vecs = _fake_embed(["problem", "method", "algo", "dataset", "setup", "results", "limitation", "future"])
    probes = [
        ("research_problem", "problem"),
        ("methodology", "method"),
        ("algorithms_techniques", "algo"),
        ("datasets", "dataset"),
        ("experimental_setup", "setup"),
        ("results_findings", "results"),
        ("limitations", "limitation"),
        ("future_work", "future"),
    ]
    paper = {"paper_label": "P1", "document_id": "doc-1", "filename": "self-rag.pdf", "chunks": chunks}
    passages, _, _, _ = svc._select_paper_evidence(paper, probes, probe_vecs, 4500)
    excerpts = [p["excerpt"] for p in passages]
    assert not any("Published as a conference paper" in e for e in excerpts)
    assert not any("arXiv preprint" in e for e in excerpts)
    assert any("ABSTRACT" in e for e in excerpts)
    assert any("PopQA" in e for e in excerpts)


def test_missing_page_metadata_never_defaults_to_page_1():
    docs = {
        "doc-1": {"document_id": "doc-1", "filename": "nopage.pdf", "status": "completed", "total_pages": 0, "total_chunks": 1},
        "doc-2": {"document_id": "doc-2", "filename": "haspage.pdf", "status": "completed", "total_pages": 2, "total_chunks": 1},
    }
    chunks_by_doc = {
        "doc-1": [{"document_id": "doc-1", "document_name": "nopage.pdf", "page_number": None, "chunk_index": 0, "text": "Abstract: RAG framework reduces hallucination."}],
        "doc-2": [{"document_id": "doc-2", "document_name": "haspage.pdf", "status": "completed", "page_number": 2, "chunk_index": 0, "text": "Abstract: RAG framework reduces hallucination."}],
    }
    store = VectorStore(dimension=4)
    svc = _build_service(docs, chunks_by_doc, store, ScriptedLLM())
    result = svc.compare_papers(["doc-1", "doc-2"])
    p1_passage = result["papers"][0]["evidence_passages"][0]
    assert p1_passage["page_number"] is None
    assert p1_passage["page_verified"] is False
    p2_passage = result["papers"][1]["evidence_passages"][0]
    assert p2_passage["page_number"] == 2
    assert p2_passage["page_verified"] is True


def test_malformed_json_retries_once_and_marks_extraction_failed():
    docs, chunks_by_doc, store = _make_sample_env(2)
    # Force core extraction for P1 to fail twice, then succeed for everything else.
    llm = ScriptedLLM(responses=["not json", "still not json"])
    svc = _build_service(docs, chunks_by_doc, store, llm)

    result = svc.compare_papers(["doc-1", "doc-2"])
    p1 = result["papers"][0]
    assert p1["extraction_status"] == "partial"
    assert p1["summary"]["status"] == "extraction_failed"
    assert p1["summary"]["text"] == EXTRACTION_FAILED_TEXT
    assert p1["extracted_facts"]["datasets"]["status"] == "extracted"
    assert any("malformed json after retry" in w.lower() for w in result["warnings"])


def test_synthesis_failure_sets_failed_status_without_hiding_papers():
    docs, chunks_by_doc, store = _make_sample_env(2)
    # P1 core, P1 eval, P2 core, P2 eval succeed; synthesis fails twice (initial + retry).
    responses = [
        json.dumps({"summary": {"text": "RAG hallucination framework [P1-S1].", "source_ids": ["P1-S1"]}, "research_problem": {"text": NOT_FOUND_TEXT, "source_ids": []}, "methodology": {"text": NOT_FOUND_TEXT, "source_ids": []}, "algorithms_techniques": {"text": NOT_FOUND_TEXT, "source_ids": []}}),
        json.dumps({"datasets": {"text": NOT_FOUND_TEXT, "source_ids": []}, "experimental_setup": {"text": NOT_FOUND_TEXT, "source_ids": []}, "results_findings": {"text": NOT_FOUND_TEXT, "source_ids": []}, "limitations": {"text": NOT_FOUND_TEXT, "source_ids": []}, "future_work": {"text": NOT_FOUND_TEXT, "source_ids": []}}),
        json.dumps({"summary": {"text": "RAG hallucination framework [P2-S1].", "source_ids": ["P2-S1"]}, "research_problem": {"text": NOT_FOUND_TEXT, "source_ids": []}, "methodology": {"text": NOT_FOUND_TEXT, "source_ids": []}, "algorithms_techniques": {"text": NOT_FOUND_TEXT, "source_ids": []}}),
        json.dumps({"datasets": {"text": NOT_FOUND_TEXT, "source_ids": []}, "experimental_setup": {"text": NOT_FOUND_TEXT, "source_ids": []}, "results_findings": {"text": NOT_FOUND_TEXT, "source_ids": []}, "limitations": {"text": NOT_FOUND_TEXT, "source_ids": []}, "future_work": {"text": NOT_FOUND_TEXT, "source_ids": []}}),
        "broken synthesis 1",
        "broken synthesis 2",
    ]
    svc = _build_service(docs, chunks_by_doc, store, ScriptedLLM(responses=responses))
    result = svc.compare_papers(["doc-1", "doc-2"])

    assert result["synthesis_status"] == "failed"
    assert result["synthesis"]["status"] == "failed"
    assert result["papers"][0]["summary"]["found"] is True
    assert any("cross-paper synthesis failed" in w.lower() for w in result["warnings"])


def test_bare_paper_labels_rejected_and_cross_paper_citations_stripped():
    docs, chunks_by_doc, store = _make_sample_env(2)

    def bad_cites(label, stage, prompt):
        sid = f"{label}-S1"
        other = "P2" if label == "P1" else "P1"
        if stage == "core":
            return {
                "summary": {
                    "text": f"RAG hallucination framework [{other}-S1] [P9-S9] [{sid}].",
                    "source_ids": [f"{other}-S1", "P9-S9", sid],
                },
                "research_problem": {"text": "Unsourced claim [P8-S8].", "source_ids": ["P8-S8"]},
                "methodology": {"text": NOT_FOUND_TEXT, "source_ids": []},
                "algorithms_techniques": {"text": NOT_FOUND_TEXT, "source_ids": []},
            }
        return {
            "datasets": {"text": NOT_FOUND_TEXT, "source_ids": []},
            "experimental_setup": {"text": NOT_FOUND_TEXT, "source_ids": []},
            "results_findings": {"text": NOT_FOUND_TEXT, "source_ids": []},
            "limitations": {"text": NOT_FOUND_TEXT, "source_ids": []},
            "future_work": {"text": NOT_FOUND_TEXT, "source_ids": []},
        }

    synthesis_payload = {
        "similarities": [{"statement": "Both use RAG.", "source_ids": ["P1", "P2"]}],
        "differences": [],
        "conflicts": [],
        "research_gaps": [],
        "future_opportunities": [],
    }
    svc = _build_service(docs, chunks_by_doc, store, ScriptedLLM(per_paper_fn=bad_cites, synthesis_payload=synthesis_payload))
    result = svc.compare_papers(["doc-1", "doc-2"])

    assert [c["source_id"] for c in result["papers"][0]["summary"]["citations"]] == ["P1-S1"]
    assert result["papers"][0]["extracted_facts"]["research_problem"]["found"] is False
    # Bare ["P1", "P2"] never fabricate page citations and fail the >= 2-paper similarity check!
    assert result["synthesis"]["similarities"] == []
    assert any(r["type"] == "similarity" for r in result["synthesis"]["rejected_claims"])


def test_compare_five_papers_and_limit_checks():
    docs, chunks_by_doc, store = _make_sample_env(6)
    llm = ScriptedLLM()
    svc = _build_service(docs, chunks_by_doc, store, llm, max_papers=5)

    result = svc.compare_papers([f"doc-{i}" for i in range(1, 6)])
    assert result["comparison_config"]["selected_count"] == 5
    # 5 * 2 focused extraction calls + 1 synthesis + 1 claim audit = 12 (linear O(N), not O(N^2)).
    assert len(llm.prompts) == 12

    with pytest.raises(ComparisonValidationError, match="at most 5 papers"):
        svc.compare_papers([f"doc-{i}" for i in range(1, 7)])

    with pytest.raises(ComparisonValidationError, match="at least 2 papers"):
        svc.compare_papers(["doc-1"])

    with pytest.raises(ComparisonValidationError, match="Duplicate paper"):
        svc.compare_papers(["doc-1", "doc-1"])


def test_conflicts_require_two_distinct_papers_and_long_pdf_bounded():
    docs, chunks_by_doc, store = _make_sample_env(2, long_doc_id="doc-1")
    synthesis_payload = {
        "similarities": [],
        "differences": [],
        "conflicts": [
            {
                "topic": "Valid conflict",
                "statement": "Papers disagree on latency.",
                "positions": [
                    {"paper_label": "P1", "claim": "Low latency [P1-S1].", "source_ids": ["P1-S1"]},
                    {"paper_label": "P2", "claim": "High latency [P2-S1].", "source_ids": ["P2-S1"]},
                ],
            },
            {
                "topic": "Invalid single-paper conflict",
                "statement": "Filtered out.",
                "positions": [
                    {"paper_label": "P1", "claim": "Only one paper [P1-S1].", "source_ids": ["P1-S1"]},
                ],
            },
        ],
        "research_gaps": [],
        "future_opportunities": [],
    }
    svc = _build_service(docs, chunks_by_doc, store, ScriptedLLM(synthesis_payload=synthesis_payload), max_chars=3000)
    result = svc.compare_papers(["doc-1", "doc-2"])

    assert result["papers"][0]["truncated_for_context"] is True
    assert len(result["synthesis"]["conflicts"]) == 1
    assert result["synthesis"]["conflicts"][0]["topic"] == "Valid conflict"


def test_extract_json_handles_fences_and_trailing_commas():
    parsed = _extract_json_object('Sure! ```json\n{"a": 1, "b": [2, 3,],}\n```')
    assert parsed == {"a": 1, "b": [2, 3]}


def test_api_endpoints_and_error_codes(monkeypatch):
    docs, chunks_by_doc, store = _make_sample_env(6)
    docs["doc-2"]["status"] = "processing"
    svc = _build_service(docs, chunks_by_doc, store, ScriptedLLM(), max_papers=5)

    monkeypatch.setattr(main_module, "paper_comparison_service", svc)
    monkeypatch.setattr(main_module, "initialize_database", lambda: None)
    monkeypatch.setattr(
        main_module.restoration_service,
        "restore",
        lambda: {"restored_documents": 6, "skipped_documents": 0},
    )

    with TestClient(main_module.app) as client:
        assert client.get("/paper-comparison/config").json()["max_papers"] == 5
        assert client.post("/paper-comparison/compare", json={"document_ids": ["doc-1", "doc-3"]}).status_code == 200
        assert client.post("/paper-comparison/compare", json={"document_ids": ["doc-1", "doc-2"]}).status_code == 409
        assert client.post("/paper-comparison/compare", json={"document_ids": ["doc-1", "missing"]}).status_code == 404
        assert client.post("/paper-comparison/compare", json={"document_ids": [f"doc-{i}" for i in range(1, 7)]}).status_code == 400
