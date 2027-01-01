
import math
import re
from numbers import Real
from threading import RLock


from backend.bm25_search import BM25Search
from backend.config import DEFAULT_CANDIDATE_K, RERANKER_BATCH_SIZE
from backend.hybrid_search import HybridSearch

_ACRONYM_DEF_PATTERN = re.compile(
    r"\b((?:[A-Za-z][A-Za-z0-9\-]*\s+){1,6}[A-Za-z][A-Za-z0-9\-]*)\s*\(([A-Z][A-Za-z0-9\-]{1,12})\)"
)
_LEADING_FILLER_PATTERN = re.compile(
    r"^(?:(?:i\s+have\s+a\s+doubt|my\s+doubt|please|can\s+you|could\s+you|tell\s+me|explain\s+about|explain|define|describe)\s+)+",
    re.IGNORECASE,
)
_COMPARISON_QUERY_PATTERN = re.compile(
    r"\b(?:difference|differences|compare|comparison|versus|vs\.?|distinguish|contrast)\b",
    re.IGNORECASE,
)
_DEFINITION_QUERY_PATTERN = re.compile(
    r"^(?:what\s+(?:is|are)(?:\s+(?:a|an|the))?|define|meaning\s+of|what\s+does)\s+(.+?)(?:\s+mean)?\s*\??$",
    re.IGNORECASE,
)
_DEFINITION_VERB_PATTERN = r"(?:is|are|refers\s+to|augments|combines|means|represents|denotes|uses|trains|introduces|defines)"
_IGNORED_ACRONYM_CONNECTORS = {"of", "and", "for", "the", "in", "to", "with", "on"}


def _looks_like_heading_stub(chunk: dict) -> bool:
    """Identify non-substantive heading/title fragments for preference-based demotion.

    Conservative by design: never flags short definitions, tables with numeric
    metrics, multi-line bullet lists, or sentences with terminal punctuation.
    """
    raw = chunk.get("text")
    if not isinstance(raw, str):
        return True
    stripped = raw.strip()
    if not stripped:
        return True
    compact_len = len("".join(stripped.split()))
    if compact_len >= 80:
        return False
    # Preserve short complete sentences, multi-line lists, bullets, and numeric rows.
    if stripped[-1] in ".!?" or "\n" in stripped:
        return False
    if re.search(r"(?:^|\s)(?:[-*•]\s|\d+\.\d+)", stripped):
        return False
    if re.search(rf"\b{_DEFINITION_VERB_PATTERN}\b", stripped, re.IGNORECASE):
        return False
    letters = [ch for ch in stripped if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    dangling_end = bool(re.search(r"(?:,|:\s*|\s(?:AND|OR|OF|FOR|THE|IN|TO|&)|-)\s*$", stripped, re.IGNORECASE))
    return upper_ratio >= 0.7 or dangling_end


def _extract_definition_target(query: str) -> str | None:
    """Extract the target concept phrase from a generic definition question."""
    cleaned = _LEADING_FILLER_PATTERN.sub("", query.strip()).strip()
    # Keep "what is" / "define" phrasing if _LEADING_FILLER_PATTERN stripped "define".
    match = _DEFINITION_QUERY_PATTERN.match(query.strip())
    if not match:
        # Handle leading conversational filler before "what is ..." (e.g. "my doubt what is a rag?").
        tail = re.sub(r"^(?:i\s+have\s+a\s+doubt|my\s+doubt|please|can\s+you|could\s+you|tell\s+me)\s+", "", query.strip(), flags=re.IGNORECASE).strip()
        match = _DEFINITION_QUERY_PATTERN.match(tail)
    if not match:
        return None
    term = re.sub(r"[?!.,;:]+$", "", match.group(1)).strip()
    if not term or len(term) > 80:
        return None
    # Strip trailing filler like "in detail" / "briefly"
    term = re.sub(r"\s+(?:briefly|simply|in\s+detail|clearly)$", "", term, flags=re.IGNORECASE).strip()
    _ = cleaned
    return term or None


def _definition_priority_tier(
    result: dict,
    *,
    target_term: str | None,
    expanded_phrase: str | None,
) -> int:
    """Assign ordering tier WITHOUT modifying any retrieval/reranker scores."""
    chunk = result.get("chunk") or {}
    if _looks_like_heading_stub(chunk):
        return 3
    if not target_term:
        return 0
    text = str(chunk.get("text", ""))
    text_cf = text.casefold()
    term_esc = re.escape(target_term)
    # Match exact standalone base term (reject hyphen-prefixed variants like SELF-RAG when asking RAG).
    standalone_term = rf"(?<![A-Za-z0-9\-]){term_esc}(?![A-Za-z0-9\-])"
    has_standalone = bool(re.search(standalone_term, text, re.IGNORECASE))
    if expanded_phrase:
        phrase_cf = expanded_phrase.casefold()
        # Tier 0: explicit "Full Phrase (TERM)" or "Full Phrase ... augments/is/..." base definition.
        if f"{phrase_cf} ({target_term.casefold()})" in text_cf:
            return 0
        if re.search(
            rf"{re.escape(expanded_phrase)}(?:\s*\([^)]+\))?\s+{_DEFINITION_VERB_PATTERN}\b",
            text,
            re.IGNORECASE,
        ):
            return 0
    if has_standalone and re.search(
        rf"{standalone_term}\s+{_DEFINITION_VERB_PATTERN}\b",
        text,
        re.IGNORECASE,
    ):
        return 0
    if has_standalone:
        return 1
    return 2


def _phrase_matches_acronym(phrase: str, acronym: str) -> bool:
    """Return True when the phrase's leading word/hyphen initials match acronym."""
    target = "".join(ch for ch in acronym.upper() if ch.isalnum())
    if len(target) < 2:
        return False
    words = [
        part
        for token in phrase.split()
        for part in token.split("-")
        if part and part.casefold() not in _IGNORED_ACRONYM_CONNECTORS
    ]
    if len(words) < len(target):
        return False
    tail_words = words[-len(target) :]
    initials = "".join(w[0].upper() for w in tail_words if w[0].isalnum())
    return initials == target


def _extract_acronym_map(chunks) -> dict[str, str]:
    """Derive a conservative acronym -> full-phrase map from indexed corpus text."""
    counts: dict[str, dict[str, int]] = {}
    for chunk in chunks:
        text = chunk.get("text")
        if not isinstance(text, str) or not text:
            continue
        for match in _ACRONYM_DEF_PATTERN.finditer(text):
            raw_phrase = " ".join(match.group(1).split()).strip()
            acronym = match.group(2).strip().upper()
            if acronym in counts and raw_phrase in counts[acronym]:
                counts[acronym][raw_phrase] += 1
                continue
            words = raw_phrase.split()
            target_len = len("".join(ch for ch in acronym if ch.isalnum()))
            # Try trimming leading non-acronym words to keep only the clean phrase.
            best_phrase = None
            for start in range(len(words)):
                candidate = " ".join(words[start:])
                if _phrase_matches_acronym(candidate, acronym):
                    # Ensure every non-connector word contributes symmetrically.
                    non_conn = [
                        part
                        for tok in candidate.split()
                        for part in tok.split("-")
                        if part and part.casefold() not in _IGNORED_ACRONYM_CONNECTORS
                    ]
                    if len(non_conn) == target_len:
                        best_phrase = candidate
                        break
            if best_phrase:
                counts.setdefault(acronym, {})
                counts[acronym][best_phrase] = counts[acronym].get(best_phrase, 0) + 1

    acronym_map: dict[str, str] = {}
    for acronym, variants in counts.items():
        # Pick the most frequent clean capitalization.
        acronym_map[acronym] = max(variants.items(), key=lambda item: (item[1], -len(item[0])))[0]
    return acronym_map


def _content_dedup_key(chunk: dict) -> tuple:
    """Non-destructive identity key ignoring document_id to collapse duplicate PDFs."""
    text = chunk.get("text", "")
    normalized_text = " ".join(str(text).split()).casefold()
    return (
        chunk.get("document_name"),
        chunk.get("page_number"),
        chunk.get("chunk_index"),
        normalized_text,
    )


def _deduplicate_candidates(candidates: list[dict]) -> list[dict]:
    """Keep the highest-ranked entry per unique passage while preserving attribution."""
    unique: list[dict] = []
    seen: set[tuple] = set()
    for candidate in candidates:
        chunk = candidate.get("chunk")
        if not isinstance(chunk, dict):
            continue
        key = _content_dedup_key(chunk)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _ensure_relevant_comparison_diversity(
    candidates: list[dict],
    *,
    query: str,
    pool_limit: int,
) -> list[dict]:
    """For comparison queries, ensure top genuinely relevant papers appear in the rerank pool.

    Never forces unrelated documents: a secondary document is only promoted when
    it matches query terms directly in its text/title or appears in both retrievers.
    """
    if not _COMPARISON_QUERY_PATTERN.search(query) or len(candidates) <= 1:
        return candidates[:pool_limit]

    # Collect distinct named terms (length >= 3, excluding generic comparison words)
    stop = {
        "difference", "differences", "between", "compare", "comparison",
        "versus", "distinguish", "contrast", "what", "the", "and", "are", "how",
    }
    query_terms = [
        tok
        for tok in re.findall(r"[A-Za-z0-9\-]+", query.casefold())
        if len(tok) >= 3 and tok not in stop
    ]

    selected: list[dict] = []
    selected_keys: set[tuple] = set()
    seen_docs: set[str] = set()

    # Pass 1: promote at most 1 highest-ranked genuinely relevant candidate per distinct doc.
    for candidate in candidates:
        chunk = candidate.get("chunk") or {}
        doc_key = chunk.get("document_name") or chunk.get("document_id")
        if not doc_key or doc_key in seen_docs:
            continue
        ranks = candidate.get("retriever_ranks") or {}
        text_cf = str(chunk.get("text", "")).casefold()
        doc_cf = str(doc_key).casefold()
        matches_query_term = any(term in text_cf or term in doc_cf for term in query_terms)
        # Require substantive relevance: matched by both retrievers OR strong text/name match.
        if (len(ranks) >= 2 and matches_query_term) or (
            query_terms and any(term in doc_cf for term in query_terms) and matches_query_term
        ):
            ckey = _content_dedup_key(chunk)
            if ckey not in selected_keys:
                selected.append(candidate)
                selected_keys.add(ckey)
                seen_docs.add(doc_key)

    # Pass 2: fill remaining slots strictly by original fused relevance score.
    for candidate in candidates:
        if len(selected) >= pool_limit:
            break
        chunk = candidate.get("chunk") or {}
        ckey = _content_dedup_key(chunk)
        if ckey in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(ckey)

    return selected[:pool_limit]


class SemanticRetriever:
    """Adapt text questions to the vector-store interface."""

    def __init__(self, vector_store, embedding_function):
        self.vector_store = vector_store
        self.embedding_function = embedding_function

    def search(self, query, top_k=5, allowed_document_ids=None):
        query_embedding = self.embedding_function([query])[0]

        if allowed_document_ids is not None:
            return self.vector_store.search(
                query_embedding,
                top_k=top_k,
                allowed_document_ids=allowed_document_ids,
            )
        return self.vector_store.search(
            query_embedding,
            top_k=top_k
        )


class RetrievalService:
    """Coordinate semantic, keyword, and hybrid retrieval."""

    def __init__(self, vector_store, embedding_function, reranker=None):
        self.lock = RLock()
        self.vector_store = vector_store
        self.semantic_retriever = SemanticRetriever(
            vector_store,
            embedding_function
        )

        self.keyword_retriever = BM25Search([])

        self.hybrid_retriever = HybridSearch(
            self.semantic_retriever,
            self.keyword_retriever
        )
        self.reranker = reranker
        self._acronym_map: dict[str, str] = {}

    def refresh(self):
        """Rebuild BM25 and corpus-derived acronym map using indexed chunks."""
        with self.lock:
            store_lock = getattr(self.vector_store, "lock", None)
            if store_lock is None:
                chunks = list(self.vector_store.chunks)
            else:
                with store_lock:
                    chunks = list(self.vector_store.chunks)
            self.keyword_retriever = BM25Search(chunks)
            self.hybrid_retriever = HybridSearch(
                self.semantic_retriever,
                self.keyword_retriever
            )
            self._acronym_map = _extract_acronym_map(chunks)

    def _prepare_retrieval_query(self, query: str) -> str:
        """Strip conversational filler and expand corpus-verified acronyms for retrieval."""
        cleaned = _LEADING_FILLER_PATTERN.sub("", query.strip()).strip()
        if not cleaned:
            cleaned = query.strip()
        expansions: list[str] = []
        if self._acronym_map:
            tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{1,12}\b", cleaned)
            seen_exp: set[str] = set()
            for tok in tokens:
                upper = tok.upper()
                if upper in self._acronym_map and upper not in seen_exp:
                    phrase = self._acronym_map[upper]
                    if phrase.casefold() not in cleaned.casefold():
                        expansions.append(phrase)
                        seen_exp.add(upper)
        if expansions:
            return f"{cleaned} {' '.join(expansions)}"
        return cleaned

    def search(self, query, top_k=5, candidate_k=None, allowed_document_ids=None):
        """Run hybrid retrieval and return deduplicated fused results."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if candidate_k is None:
            candidate_k = max(top_k * 3, DEFAULT_CANDIDATE_K)

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        with self.lock:
            retrieval_query = self._prepare_retrieval_query(query)
            fetch_k = max(candidate_k, top_k * 2)
            if allowed_document_ids is not None:
                raw_results = self.hybrid_retriever.get_fused_candidates(
                    retrieval_query,
                    fetch_k,
                    allowed_document_ids=allowed_document_ids,
                )
            else:
                raw_results = self.hybrid_retriever.get_fused_candidates(
                    retrieval_query,
                    fetch_k,
                )
            return _deduplicate_candidates(raw_results)[:top_k]

    def reranked_search(
        self,
        query,
        top_k=5,
        candidate_k=None,
        reranker_batch_size=RERANKER_BATCH_SIZE,
        allowed_document_ids=None,
    ):
        """Fuse candidates, deduplicate, rerank, and return the top reranked results."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if candidate_k is None:
            candidate_k = max(top_k * 6, 30, DEFAULT_CANDIDATE_K)
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int):
            raise TypeError("candidate_k must be an integer.")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")
        if isinstance(reranker_batch_size, bool) or not isinstance(reranker_batch_size, int):
            raise TypeError("reranker_batch_size must be an integer.")
        if reranker_batch_size <= 0:
            raise ValueError("reranker_batch_size must be greater than zero.")
        if self.reranker is None:
            raise ValueError("A reranker dependency is required for reranked_search.")
        if not callable(getattr(self.reranker, "rerank", None)):
            raise ValueError("The configured reranker must provide a callable rerank method.")

        with self.lock:
            retrieval_query = self._prepare_retrieval_query(query)
            if allowed_document_ids is not None:
                candidates = self.hybrid_retriever.get_fused_candidates(
                    retrieval_query,
                    candidate_k,
                    allowed_document_ids=allowed_document_ids,
                )
            else:
                candidates = self.hybrid_retriever.get_fused_candidates(
                    retrieval_query,
                    candidate_k,
                )

        # Validate chunk objects then collapse duplicate passages non-destructively.
        valid_candidates = []
        for candidate in candidates:
            chunk = candidate.get("chunk")
            if not isinstance(chunk, dict):
                raise ValueError("Fused candidate is missing a valid chunk.")
            valid_candidates.append(candidate)

        unique_candidates = _deduplicate_candidates(valid_candidates)
        unique_candidates = _ensure_relevant_comparison_diversity(
            unique_candidates,
            query=query,
            pool_limit=candidate_k,
        )

        if not unique_candidates:
            return []

        rerank_query = _LEADING_FILLER_PATTERN.sub("", query.strip()).strip() or query.strip()
        is_comparison = bool(_COMPARISON_QUERY_PATTERN.search(query))
        definition_target = None if is_comparison else _extract_definition_target(query)
        expanded_phrase = (
            self._acronym_map.get(definition_target.upper())
            if definition_target
            else None
        )
        # Expand rerank pool slightly when demoting heading stubs or ordering definitions.
        rerank_top_k = len(unique_candidates) if (is_comparison or definition_target) else min(len(unique_candidates), max(top_k * 2, top_k + 4))

        try:
            reranked_results = self.reranker.rerank(
                rerank_query,
                unique_candidates,
                top_k=rerank_top_k,
                batch_size=reranker_batch_size,
            )
        except Exception as exc:
            raise RuntimeError(f"Reranker failed: {exc}") from exc

        if not isinstance(reranked_results, list):
            raise RuntimeError("Reranker failed: reranker output must be a list.")

        validated_results = []
        valid_candidate_keys = {
            self.hybrid_retriever._chunk_key(candidate["chunk"])
            for candidate in unique_candidates
        }
        returned_keys = set()
        for index, result in enumerate(reranked_results):
            if not isinstance(result, dict):
                raise RuntimeError(
                    f"Reranker failed: result {index} must be a dictionary."
                )
            chunk = result.get("chunk")
            if not isinstance(chunk, dict):
                raise RuntimeError(
                    f"Reranker failed: result {index} has no usable chunk."
                )
            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise RuntimeError(
                    f"Reranker failed: result {index} has no usable chunk text."
                )
            result_key = self.hybrid_retriever._chunk_key(chunk)
            if result_key not in valid_candidate_keys:
                raise RuntimeError(
                    f"Reranker failed: result {index} contains an unknown chunk."
                )
            if result_key in returned_keys:
                raise RuntimeError(
                    f"Reranker failed: result {index} duplicates a chunk."
                )
            returned_keys.add(result_key)
            score = result.get("reranker_score")
            if (
                isinstance(score, bool)
                or not isinstance(score, Real)
                or not math.isfinite(float(score))
            ):
                raise RuntimeError(
                    f"Reranker failed: result {index} has invalid reranker_score."
                )
            validated_results.append(result)

        expected_count = min(top_k, len(unique_candidates))
        if len(validated_results) < expected_count:
            raise RuntimeError(
                "Reranker failed: reranker output count is smaller than "
                f"{expected_count}."
            )

        # Preference-based stub demotion (preserves original scores & keeps stubs if needed).
        substantive = [r for r in validated_results if not _looks_like_heading_stub(r["chunk"])]
        stubs = [r for r in validated_results if _looks_like_heading_stub(r["chunk"])]
        ordered = substantive + stubs

        # Generic, corpus-driven definition-first ordering (scores untouched).
        if definition_target:
            ordered = sorted(
                ordered,
                key=lambda r: _definition_priority_tier(
                    r,
                    target_term=definition_target,
                    expanded_phrase=expanded_phrase,
                ),
            )

        if not is_comparison or top_k < 2 or len(ordered) <= 1:
            return ordered[:expected_count]

        # Relevance-first comparison diversity: only if top_k collapsed to 1 document
        # AND a distinct document genuinely matches the query terms with a competitive score.
        top_slice = ordered[:expected_count]
        top_docs = {
            (r["chunk"].get("document_name") or r["chunk"].get("document_id"))
            for r in top_slice
        }
        if len(top_docs) >= 2:
            return top_slice

        stop = {
            "difference", "differences", "between", "compare", "comparison",
            "versus", "distinguish", "contrast", "what", "the", "and", "are", "how",
        }
        query_terms = [
            tok
            for tok in re.findall(r"[A-Za-z0-9\-]+", rerank_query.casefold())
            if len(tok) >= 3 and tok not in stop
        ]
        for candidate in ordered[expected_count:]:
            chunk = candidate["chunk"]
            doc_key = chunk.get("document_name") or chunk.get("document_id")
            if not doc_key or doc_key in top_docs:
                continue
            score = float(candidate["reranker_score"])
            text_cf = chunk.get("text", "").casefold()
            doc_cf = str(doc_key).casefold()
            matches_term = any(t in text_cf or t in doc_cf for t in query_terms)
            # Strict relevance gate: MS-MARCO logits are uncalibrated (irrelevant
            # passages typically score < -6; a relevant base paper that predates a
            # newer variant can score slightly below 0, e.g. -0.8). Require both
            # direct query-term match and a competitive logit (>= -2.0).
            if matches_term and score >= -2.0:
                return top_slice[:-1] + [candidate]
        return top_slice
