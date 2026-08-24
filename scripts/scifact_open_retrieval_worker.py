

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import importlib.metadata
import inspect
import json
import math
import os
import socket
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path("/home/x2l44/citation-faithfulness-pr1").resolve()
OPEN_DATA_ROOT = Path("/home/x2l44/citation-faithfulness-large/scifact_open_release/data").resolve()

CLAIMS_PATH = OPEN_DATA_ROOT / "claims.jsonl"
CLAIMS_METADATA_PATH = OPEN_DATA_ROOT / "claims_metadata.jsonl"
CORPUS_PATH = OPEN_DATA_ROOT / "corpus.jsonl"
CANDIDATES_PATH = OPEN_DATA_ROOT / "corpus_candidates.jsonl"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "scifact_open_retrieval"
RECORDS_DIR = OUTPUT_ROOT / "records"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PROVENANCE_DIR = OUTPUT_ROOT / "provenance"

BGE_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
BGE_SNAPSHOT = (
    PROJECT_ROOT
    / "cache"
    / "huggingface"
    / "hub"
    / "models--BAAI--bge-base-en-v1.5"
    / "snapshots"
    / BGE_REVISION
)

STAGE6_REPORT = REPORTS_DIR / "notebook_27_stage_6_final_ranking_contract.json"
EXPECTED_STAGE6_REPORT_SHA256 = "e993e263804f21d98b5d7ccb1d8fb0a1a31d49c8c3d7d4ab2f592fe664473263"

STAGE6_GATE = REPORTS_DIR / "notebook_27_stage_6_quality_gate.json"
EXPECTED_STAGE6_GATE_SHA256 = "b865a528c38e8c8181bc5a5e35d9d397410b349bf0281e59b47007f58d373ccc"

EXPECTED_RAW_SHA256 = {
    "claims": "ecd7a1bec2fc1b483f9127f6d0927ff17ebeb08e120088c6e037dfc85ce2b63b",
    "claims_metadata": "8151419a85d7dabe076c0b38d9cf4cb96ad59dec3c3b1be1781b2b75c1d93195",
    "corpus": "ae01ebc375974110b7e672ce1a1866ba56ec15e450f4aededfd2f263aa1b640a",
    "candidates": "664801e5088c177cd09c01bb410b61e73312bf393f88726f2b9ffb8416f44e0f",
}

EXPECTED_CLAIMS = 279
EXPECTED_EVIDENCE_CLAIMS = 206
EXPECTED_NO_EVIDENCE_CLAIMS = 73
EXPECTED_EVIDENCE_PAIRS = 460
EXPECTED_CITATION_PAIRS = 209
EXPECTED_POOLING_PAIRS = 251
EXPECTED_FULL_DOCUMENTS = 500_000
EXPECTED_RESTRICTED_DOCUMENTS = 5_183
EXPECTED_FULL_SENTENCES = 4_086_275

BM25_K1 = 1.5
BM25_B = 0.75
BM25_EPSILON = 0.25
BM25_TOP_K = 100

DENSE_TOP_K = 100
DENSE_BLOCK_SENTENCES = 8192
QUERY_BATCH_SIZE = 256
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

RRF_K = 60
HYBRID_TOP_K = 10
C4_CONTEXT_K = 5

ARMS = ("restricted_5183", "open_500k")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def frozen_tokenize(text: str) -> list[str]:
    return str(text).lower().split()


def load_claims() -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    with CLAIMS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            claim_id = int(row["id"])
            claim_text = str(row["claim"]).strip()
            claims.append(
                {
                    "claim_id": claim_id,
                    "claim_text": claim_text,
                    "raw": row,
                }
            )

    if len(claims) != EXPECTED_CLAIMS:
        raise ValueError(f"Expected {EXPECTED_CLAIMS} claims, found {len(claims)}.")

    ids = [record["claim_id"] for record in claims]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate SciFact-Open claim IDs detected.")

    return claims


def _normalise_evidence_value(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def extract_evidence_targets(raw_claim: dict[str, Any]) -> dict[str, Any]:
    evidence = raw_claim.get("evidence") or {}

    entries: list[tuple[int, dict[str, Any]]] = []

    if isinstance(evidence, dict):
        for doc_key, value in evidence.items():
            doc_id = int(doc_key)
            for item in _normalise_evidence_value(value):
                entries.append((doc_id, item))

    elif isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, dict):
                continue
            raw_doc_id = (
                item.get("doc_id")
                if item.get("doc_id") is not None
                else item.get("document_id")
            )
            if raw_doc_id is None:
                raise ValueError("Evidence list item is missing a document ID.")
            entries.append((int(raw_doc_id), item))

    else:
        raise TypeError("Unexpected SciFact-Open evidence structure.")

    annotated_doc_ids: set[int] = set()
    citation_sentence_keys: set[str] = set()
    pooling_sentence_keys: set[str] = set()

    citation_pairs = 0
    pooling_pairs = 0

    for doc_id, item in entries:
        annotated_doc_ids.add(doc_id)

        provenance = str(item.get("provenance") or "").strip().lower()
        sentence_indices = item.get("sentences") or []

        if provenance == "citation":
            citation_pairs += 1
            for sentence_index in sentence_indices:
                citation_sentence_keys.add(f"{doc_id}:{int(sentence_index)}")

        elif provenance == "pooling":
            pooling_pairs += 1
            for sentence_index in sentence_indices:
                pooling_sentence_keys.add(f"{doc_id}:{int(sentence_index)}")

        else:
            raise ValueError(
                f"Unexpected evidence provenance {provenance!r} "
                f"for claim {raw_claim.get('id')} document {doc_id}."
            )

    return {
        "annotated_document_ids": sorted(annotated_doc_ids),
        "citation_sentence_keys": sorted(citation_sentence_keys),
        "pooling_sentence_keys": sorted(pooling_sentence_keys),
        "any_highlight_sentence_keys": sorted(
            citation_sentence_keys | pooling_sentence_keys
        ),
        "evidence_pair_count": len(entries),
        "citation_pair_count": citation_pairs,
        "pooling_pair_count": pooling_pairs,
    }


def validate_evidence_population(claims: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    targets: dict[int, dict[str, Any]] = {}

    evidence_claims = 0
    no_evidence_claims = 0
    total_pairs = 0
    citation_pairs = 0
    pooling_pairs = 0

    for claim in claims:
        target = extract_evidence_targets(claim["raw"])
        targets[claim["claim_id"]] = target

        if target["annotated_document_ids"]:
            evidence_claims += 1
        else:
            no_evidence_claims += 1

        total_pairs += target["evidence_pair_count"]
        citation_pairs += target["citation_pair_count"]
        pooling_pairs += target["pooling_pair_count"]

    observed = {
        "evidence_claims": evidence_claims,
        "no_evidence_claims": no_evidence_claims,
        "evidence_pairs": total_pairs,
        "citation_pairs": citation_pairs,
        "pooling_pairs": pooling_pairs,
    }

    expected = {
        "evidence_claims": EXPECTED_EVIDENCE_CLAIMS,
        "no_evidence_claims": EXPECTED_NO_EVIDENCE_CLAIMS,
        "evidence_pairs": EXPECTED_EVIDENCE_PAIRS,
        "citation_pairs": EXPECTED_CITATION_PAIRS,
        "pooling_pairs": EXPECTED_POOLING_PAIRS,
    }

    if observed != expected:
        raise ValueError(
            "SciFact-Open evidence parser did not reproduce the frozen "
            f"Notebook-25 counts.\nExpected: {expected}\nObserved: {observed}"
        )

    return targets


def iter_sentence_rows(corpus_path: Path) -> Iterable[dict[str, Any]]:
    open_row_index = 0
    restricted_row_index = 0
    previous_doc_id: int | None = None

    with corpus_path.open("r", encoding="utf-8") as handle:
        for document_position, line in enumerate(handle):
            if not line.strip():
                continue

            document = json.loads(line)
            doc_id = int(document["doc_id"])

            if previous_doc_id is not None and doc_id <= previous_doc_id:
                raise ValueError(
                    "SciFact-Open corpus is not strictly ordered by doc_id. "
                    "The frozen sentence-row ordering cannot be applied "
                    "without an explicit external sort."
                )
            previous_doc_id = doc_id

            title = str(document.get("title") or "")
            abstract = document.get("abstract")
            if not isinstance(abstract, list):
                raise TypeError(f"Document {doc_id} abstract is not a list.")

            scifact_orig = bool(document.get("scifact_orig", False))

            current_restricted_index: int | None

            for sentence_index, sentence in enumerate(abstract):
                if scifact_orig:
                    current_restricted_index = restricted_row_index
                    restricted_row_index += 1
                else:
                    current_restricted_index = None

                yield {
                    "document_position": document_position,
                    "doc_id": doc_id,
                    "title": title,
                    "sentence_index": int(sentence_index),
                    "sentence_key": f"{doc_id}:{sentence_index}",
                    "sentence_text": str(sentence).strip(),
                    "scifact_orig": scifact_orig,
                    "open_row_index": open_row_index,
                    "restricted_row_index": current_restricted_index,
                }

                open_row_index += 1


def validate_static_inputs() -> None:
    required = {
        "claims": CLAIMS_PATH,
        "claims_metadata": CLAIMS_METADATA_PATH,
        "corpus": CORPUS_PATH,
        "candidates": CANDIDATES_PATH,
        "stage6_report": STAGE6_REPORT,
        "stage6_gate": STAGE6_GATE,
    }

    for label, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")

    if sha256_file(STAGE6_REPORT) != EXPECTED_STAGE6_REPORT_SHA256:
        raise ValueError("Stage-6 report SHA mismatch.")

    if sha256_file(STAGE6_GATE) != EXPECTED_STAGE6_GATE_SHA256:
        raise ValueError("Stage-6 quality-gate SHA mismatch.")

    gate = load_json(STAGE6_GATE)
    if gate.get("status") != "PASSED":
        raise ValueError("Stage-6 quality gate is not PASSED.")
    if gate.get("freeze_status") != "RANKING_CONTRACT_FROZEN":
        raise ValueError("Stage-6 ranking contract is not frozen.")

    if not BGE_SNAPSHOT.is_dir():
        raise FileNotFoundError(f"Pinned BGE snapshot missing: {BGE_SNAPSHOT}")



def validate_corpus_structure() -> dict[str, int]:
    documents = 0
    restricted_documents = 0
    sentences = 0
    restricted_sentences = 0
    previous_doc_id: int | None = None

    with CORPUS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            document = json.loads(line)
            doc_id = int(document["doc_id"])

            if previous_doc_id is not None and doc_id <= previous_doc_id:
                raise ValueError(
                    "Official corpus.jsonl is not strictly ordered by doc_id."
                )
            previous_doc_id = doc_id

            abstract = document.get("abstract")
            if not isinstance(abstract, list):
                raise TypeError(f"Document {doc_id} abstract is not a list.")

            scifact_orig = bool(document.get("scifact_orig", False))

            documents += 1
            sentences += len(abstract)

            if scifact_orig:
                restricted_documents += 1
                restricted_sentences += len(abstract)

    if documents != EXPECTED_FULL_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_FULL_DOCUMENTS:,} documents, found {documents:,}."
        )

    if restricted_documents != EXPECTED_RESTRICTED_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_RESTRICTED_DOCUMENTS:,} restricted documents, "
            f"found {restricted_documents:,}."
        )

    if sentences != EXPECTED_FULL_SENTENCES:
        raise ValueError(
            f"Expected {EXPECTED_FULL_SENTENCES:,} sentences, found {sentences:,}."
        )

    return {
        "documents": documents,
        "restricted_documents": restricted_documents,
        "sentences": sentences,
        "restricted_sentences": restricted_sentences,
    }


def validate_raw_hashes() -> dict[str, str]:
    observed = {
        "claims": sha256_file(CLAIMS_PATH),
        "claims_metadata": sha256_file(CLAIMS_METADATA_PATH),
        "corpus": sha256_file(CORPUS_PATH),
        "candidates": sha256_file(CANDIDATES_PATH),
    }

    if observed != EXPECTED_RAW_SHA256:
        raise ValueError(
            "Official SciFact-Open raw-file SHA mismatch.\n"
            f"Expected: {EXPECTED_RAW_SHA256}\nObserved: {observed}"
        )

    if count_jsonl(CLAIMS_PATH) != EXPECTED_CLAIMS:
        raise ValueError("Unexpected claims.jsonl row count.")
    if count_jsonl(CLAIMS_METADATA_PATH) != EXPECTED_CLAIMS:
        raise ValueError("Unexpected claims_metadata.jsonl row count.")
    if count_jsonl(CORPUS_PATH) != EXPECTED_FULL_DOCUMENTS:
        raise ValueError("Unexpected corpus.jsonl row count.")

    return observed


def validate_bm25_runtime() -> dict[str, Any]:
    from rank_bm25 import BM25Okapi

    signature = inspect.signature(BM25Okapi.__init__)

    def default(name: str) -> float:
        value = signature.parameters[name].default
        return float(value)

    observed = {
        "package_version": importlib.metadata.version("rank-bm25"),
        "signature": str(signature),
        "k1": default("k1"),
        "b": default("b"),
        "epsilon": default("epsilon"),
    }

    if observed["package_version"] != "0.2.2":
        raise ValueError(f"Unexpected rank-bm25 version: {observed['package_version']}")
    if not math.isclose(observed["k1"], BM25_K1):
        raise ValueError("Unexpected BM25 k1 runtime default.")
    if not math.isclose(observed["b"], BM25_B):
        raise ValueError("Unexpected BM25 b runtime default.")
    if not math.isclose(observed["epsilon"], BM25_EPSILON):
        raise ValueError("Unexpected BM25 epsilon runtime default.")

    return observed


def build_term_to_queries(
    query_tokens: list[list[str]],
) -> dict[str, set[int]]:
    mapping: dict[str, set[int]] = {}
    for query_index, tokens in enumerate(query_tokens):
        for token in tokens:
            mapping.setdefault(token, set()).add(query_index)
    return mapping


def update_document_frequency(
    df: dict[str, int],
    tokens: list[str],
) -> None:
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        if token in df:
            df[token] += 1
        else:
            df[token] = 1


def finalise_bm25_statistics(
    df: dict[str, int],
    corpus_size: int,
    total_document_length: int,
    query_terms: set[str],
) -> dict[str, Any]:
    if corpus_size <= 0:
        raise ValueError("BM25 corpus is empty.")
    if not df:
        raise ValueError("BM25 vocabulary is empty.")

    average_document_length = total_document_length / corpus_size

    idf_sum = 0.0
    query_raw_idf: dict[str, float] = {}

    for term, frequency in df.items():
        value = math.log(corpus_size - frequency + 0.5) - math.log(frequency + 0.5)
        idf_sum += value
        if term in query_terms:
            query_raw_idf[term] = value

    average_idf = idf_sum / len(df)
    epsilon_floor = BM25_EPSILON * average_idf

    if average_idf <= 0:
        raise ValueError(
            "BM25 average IDF is not positive. "
            "Streaming top-k zero-score assumptions require review."
        )

    query_idf: dict[str, float] = {}
    for term in query_terms:
        raw = query_raw_idf.get(term)
        if raw is None:
            query_idf[term] = 0.0
        elif raw < 0:
            query_idf[term] = epsilon_floor
        else:
            query_idf[term] = raw

    return {
        "corpus_size": corpus_size,
        "total_document_length": total_document_length,
        "average_document_length": float(average_document_length),
        "vocabulary_size": len(df),
        "average_idf": float(average_idf),
        "epsilon_floor": float(epsilon_floor),
        "query_idf": query_idf,
    }


def heap_key(score: float, row_index: int) -> tuple[float, int, int]:
    return (float(score), -int(row_index), int(row_index))


def update_topk_heap(
    heap: list[tuple[float, int, int]],
    score: float,
    row_index: int,
    k: int,
) -> None:
    item = heap_key(score, row_index)
    if len(heap) < k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def heap_to_ranked(
    heap: list[tuple[float, int, int]],
) -> list[tuple[int, float]]:
    ranked = sorted(
        ((row_index, float(score)) for score, _, row_index in heap),
        key=lambda item: (-item[1], item[0]),
    )
    return ranked


def score_sentence_for_query(
    frequencies: dict[str, int],
    document_length: int,
    query_tokens: list[str],
    statistics: dict[str, Any],
) -> np.float32:
    average_document_length = statistics["average_document_length"]
    length_normalisation = BM25_K1 * (
        1.0
        - BM25_B
        + BM25_B * document_length / average_document_length
    )

    score = 0.0

    for query_term in query_tokens:
        term_frequency = frequencies.get(query_term, 0)
        if not term_frequency:
            continue

        term_idf = statistics["query_idf"].get(query_term, 0.0)
        score += term_idf * (
            term_frequency * (BM25_K1 + 1.0)
        ) / (
            term_frequency + length_normalisation
        )

    return np.float32(score)


def new_bm25_heaps(query_count: int) -> list[list[tuple[float, int, int]]]:
    return [[] for _ in range(query_count)]


def update_bm25_arm_for_row(
    heaps: list[list[tuple[float, int, int]]],
    row_index: int,
    tokens: list[str],
    query_tokens: list[list[str]],
    term_to_queries: dict[str, set[int]],
    statistics: dict[str, Any],
) -> None:
    frequencies: dict[str, int] = {}
    touched_queries: set[int] = set()

    for token in tokens:
        frequencies[token] = frequencies.get(token, 0) + 1
        touched_queries.update(term_to_queries.get(token, ()))

    if row_index < BM25_TOP_K:
        query_indices = range(len(query_tokens))
    else:
        query_indices = sorted(touched_queries)

    document_length = len(tokens)

    for query_index in query_indices:
        if query_index in touched_queries:
            score = score_sentence_for_query(
                frequencies,
                document_length,
                query_tokens[query_index],
                statistics,
            )
        else:
            score = np.float32(0.0)

        update_topk_heap(
            heaps[query_index],
            float(score),
            row_index,
            BM25_TOP_K,
        )


def bm25_pass1(
    query_terms: set[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    open_df: dict[str, int] = {}
    restricted_df: dict[str, int] = {}

    open_sentence_count = 0
    restricted_sentence_count = 0
    open_total_length = 0
    restricted_total_length = 0

    for row in iter_sentence_rows(CORPUS_PATH):
        tokens = frozen_tokenize(row["sentence_text"])

        open_sentence_count += 1
        open_total_length += len(tokens)
        update_document_frequency(open_df, tokens)

        if row["scifact_orig"]:
            restricted_sentence_count += 1
            restricted_total_length += len(tokens)
            update_document_frequency(restricted_df, tokens)

        if open_sentence_count % 250_000 == 0:
            print(
                f"BM25 pass 1: {open_sentence_count:,}/{EXPECTED_FULL_SENTENCES:,} sentences",
                flush=True,
            )

    if open_sentence_count != EXPECTED_FULL_SENTENCES:
        raise ValueError(
            f"Expected {EXPECTED_FULL_SENTENCES:,} sentences, found {open_sentence_count:,}."
        )

    open_stats = finalise_bm25_statistics(
        open_df,
        open_sentence_count,
        open_total_length,
        query_terms,
    )
    restricted_stats = finalise_bm25_statistics(
        restricted_df,
        restricted_sentence_count,
        restricted_total_length,
        query_terms,
    )

    corpus_counts = {
        "documents": EXPECTED_FULL_DOCUMENTS,
        "restricted_documents": EXPECTED_RESTRICTED_DOCUMENTS,
        "sentences": open_sentence_count,
        "restricted_sentences": restricted_sentence_count,
    }

    del open_df
    del restricted_df
    gc.collect()

    return open_stats, restricted_stats, corpus_counts


def bm25_pass2(
    query_tokens: list[list[str]],
    open_stats: dict[str, Any],
    restricted_stats: dict[str, Any],
) -> dict[str, list[list[tuple[int, float]]]]:
    term_to_queries = build_term_to_queries(query_tokens)

    open_heaps = new_bm25_heaps(len(query_tokens))
    restricted_heaps = new_bm25_heaps(len(query_tokens))

    completed = 0

    for row in iter_sentence_rows(CORPUS_PATH):
        tokens = frozen_tokenize(row["sentence_text"])

        update_bm25_arm_for_row(
            open_heaps,
            int(row["open_row_index"]),
            tokens,
            query_tokens,
            term_to_queries,
            open_stats,
        )

        if row["scifact_orig"]:
            update_bm25_arm_for_row(
                restricted_heaps,
                int(row["restricted_row_index"]),
                tokens,
                query_tokens,
                term_to_queries,
                restricted_stats,
            )

        completed += 1
        if completed % 250_000 == 0:
            print(
                f"BM25 pass 2: {completed:,}/{EXPECTED_FULL_SENTENCES:,} sentences",
                flush=True,
            )

    return {
        "open_500k": [heap_to_ranked(heap) for heap in open_heaps],
        "restricted_5183": [heap_to_ranked(heap) for heap in restricted_heaps],
    }


def update_dense_global_heaps(
    heaps: list[list[tuple[float, int, int]]],
    block_candidates: list[list[tuple[int, float]]],
) -> None:
    for query_index, candidates in enumerate(block_candidates):
        for row_index, score in candidates:
            update_topk_heap(
                heaps[query_index],
                float(np.float32(score)),
                int(row_index),
                DENSE_TOP_K,
            )


def faiss_block_topk(
    query_embeddings: np.ndarray,
    block_embeddings: np.ndarray,
    row_indices: np.ndarray,
) -> list[list[tuple[int, float]]]:
    import faiss

    if len(block_embeddings) != len(row_indices):
        raise ValueError("Dense block embeddings and row IDs differ in length.")

    if len(block_embeddings) == 0:
        return [[] for _ in range(len(query_embeddings))]

    block_embeddings = np.ascontiguousarray(block_embeddings, dtype=np.float32)
    query_embeddings = np.ascontiguousarray(query_embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(block_embeddings.shape[1])
    index.add(block_embeddings)

    n = len(block_embeddings)
    target_k = min(DENSE_TOP_K, n)

    if n <= target_k:
        probe_k = n
    else:
        probe_k = min(n, target_k + 1)

    while True:
        scores, local_indices = index.search(query_embeddings, probe_k)

        if probe_k >= n or target_k >= n:
            break

        cutoff = scores[:, target_k - 1]
        last = scores[:, probe_k - 1]

        tie_reaches_probe_boundary = bool(
            np.any(
                np.equal(cutoff, last)
            )
        )

        if not tie_reaches_probe_boundary:
            break

        new_probe = min(n, max(probe_k + 1, probe_k * 2))
        if new_probe == probe_k:
            break
        probe_k = new_probe

    output: list[list[tuple[int, float]]] = []

    for query_index in range(len(query_embeddings)):
        candidates: list[tuple[int, float]] = []

        for position in range(probe_k):
            local_index = int(local_indices[query_index, position])
            if local_index < 0:
                continue
            candidates.append(
                (
                    int(row_indices[local_index]),
                    float(np.float32(scores[query_index, position])),
                )
            )

        candidates.sort(
            key=lambda item: (-item[1], item[0])
        )
        output.append(candidates[:target_k])

    return output


def dense_streaming_retrieval(
    claims: list[dict[str, Any]],
) -> tuple[dict[str, list[list[tuple[int, float]]]], dict[str, Any]]:
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside retrieval worker.")

    faiss.omp_set_num_threads(
        int(os.environ.get("SLURM_CPUS_PER_TASK") or 16)
    )

    model = SentenceTransformer(
        str(BGE_SNAPSHOT),
        device="cuda",
    )

    query_texts = [
        QUERY_INSTRUCTION + claim["claim_text"]
        for claim in claims
    ]

    query_embeddings = model.encode(
        query_texts,
        batch_size=QUERY_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_embeddings = np.ascontiguousarray(query_embeddings, dtype=np.float32)

    if query_embeddings.shape != (EXPECTED_CLAIMS, 768):
        raise ValueError(
            f"Unexpected query embedding shape: {query_embeddings.shape}"
        )

    open_heaps = new_bm25_heaps(len(claims))
    restricted_heaps = new_bm25_heaps(len(claims))

    block_texts: list[str] = []
    block_open_rows: list[int] = []
    block_restricted_rows: list[int | None] = []
    total_sentences = 0
    blocks = 0

    def flush_block() -> None:
        nonlocal block_texts
        nonlocal block_open_rows
        nonlocal block_restricted_rows
        nonlocal blocks

        if not block_texts:
            return

        embeddings = model.encode(
            block_texts,
            batch_size=QUERY_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        if embeddings.shape[1] != 768:
            raise ValueError(f"Unexpected corpus embedding shape: {embeddings.shape}")

        open_candidates = faiss_block_topk(
            query_embeddings,
            embeddings,
            np.asarray(block_open_rows, dtype=np.int64),
        )
        update_dense_global_heaps(open_heaps, open_candidates)

        restricted_positions = [
            index
            for index, row_index in enumerate(block_restricted_rows)
            if row_index is not None
        ]

        if restricted_positions:
            restricted_embeddings = embeddings[
                np.asarray(restricted_positions, dtype=np.int64)
            ]
            restricted_row_ids = np.asarray(
                [
                    int(block_restricted_rows[index])
                    for index in restricted_positions
                ],
                dtype=np.int64,
            )

            restricted_candidates = faiss_block_topk(
                query_embeddings,
                restricted_embeddings,
                restricted_row_ids,
            )
            update_dense_global_heaps(restricted_heaps, restricted_candidates)

        blocks += 1
        if blocks % 25 == 0:
            print(
                f"Dense retrieval: processed {total_sentences:,}/"
                f"{EXPECTED_FULL_SENTENCES:,} sentences in {blocks:,} blocks",
                flush=True,
            )

        block_texts = []
        block_open_rows = []
        block_restricted_rows = []

    for row in iter_sentence_rows(CORPUS_PATH):
        block_texts.append(row["sentence_text"])
        block_open_rows.append(int(row["open_row_index"]))
        block_restricted_rows.append(row["restricted_row_index"])
        total_sentences += 1

        if len(block_texts) >= DENSE_BLOCK_SENTENCES:
            flush_block()

    flush_block()

    if total_sentences != EXPECTED_FULL_SENTENCES:
        raise ValueError("Dense pass sentence count differs from frozen corpus count.")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    results = {
        "open_500k": [heap_to_ranked(heap) for heap in open_heaps],
        "restricted_5183": [heap_to_ranked(heap) for heap in restricted_heaps],
    }

    provenance = {
        "blocks": blocks,
        "block_sentences": DENSE_BLOCK_SENTENCES,
        "query_embedding_shape": list(query_embeddings.shape),
        "query_batch_size": QUERY_BATCH_SIZE,
        "model_snapshot": str(BGE_SNAPSHOT),
        "revision": BGE_REVISION,
        "similarity": "FAISS_INDEXFLATIP_PER_BLOCK_ON_NORMALISED_FLOAT32_EMBEDDINGS",
        "full_embedding_matrix_persisted": False,
        "exact_dense_score_ties": (
            "expanded_at_block_cutoff_then_deterministically_ordered_by_row_index"
        ),
    }

    return results, provenance


def fuse_rrf_rankings(
    bm25_ranked: list[tuple[int, float]],
    dense_ranked: list[tuple[int, float]],
) -> list[dict[str, Any]]:
    bm25_rank_lookup = {
        int(row_index): rank
        for rank, (row_index, _) in enumerate(bm25_ranked, start=1)
    }
    dense_rank_lookup = {
        int(row_index): rank
        for rank, (row_index, _) in enumerate(dense_ranked, start=1)
    }

    bm25_score_lookup = {
        int(row_index): float(score)
        for row_index, score in bm25_ranked
    }
    dense_score_lookup = {
        int(row_index): float(score)
        for row_index, score in dense_ranked
    }

    candidate_row_indices = set(bm25_rank_lookup) | set(dense_rank_lookup)

    fused_candidates: list[dict[str, Any]] = []

    for row_index in candidate_row_indices:
        bm25_rank = bm25_rank_lookup.get(row_index)
        dense_rank = dense_rank_lookup.get(row_index)

        rrf_score = 0.0

        if bm25_rank is not None:
            rrf_score += 1.0 / (RRF_K + bm25_rank)

        if dense_rank is not None:
            rrf_score += 1.0 / (RRF_K + dense_rank)

        component_ranks = [
            rank
            for rank in (bm25_rank, dense_rank)
            if rank is not None
        ]

        fused_candidates.append(
            {
                "retrieval_row_index": int(row_index),
                "bm25_rank": bm25_rank,
                "dense_rank": dense_rank,
                "bm25_score": bm25_score_lookup.get(row_index),
                "dense_score": dense_score_lookup.get(row_index),
                "rrf_score": float(rrf_score),
                "best_component_rank": min(component_ranks),
            }
        )

    fused_candidates.sort(
        key=lambda candidate: (
            -candidate["rrf_score"],
            candidate["best_component_rank"],
            candidate["retrieval_row_index"],
        )
    )

    return fused_candidates[:HYBRID_TOP_K]


def resolve_candidate_metadata(
    bm25_results: dict[str, list[list[tuple[int, float]]]],
    dense_results: dict[str, list[list[tuple[int, float]]]],
    hybrid_results: dict[str, list[list[dict[str, Any]]]],
) -> dict[str, dict[int, dict[str, Any]]]:
    open_targets: set[int] = set()
    restricted_targets: set[int] = set()

    for arm, target in (
        ("open_500k", open_targets),
        ("restricted_5183", restricted_targets),
    ):
        for per_claim in bm25_results[arm]:
            target.update(row_index for row_index, _ in per_claim)
        for per_claim in dense_results[arm]:
            target.update(row_index for row_index, _ in per_claim)
        for per_claim in hybrid_results[arm]:
            target.update(
                int(candidate["retrieval_row_index"])
                for candidate in per_claim
            )

    metadata = {
        "open_500k": {},
        "restricted_5183": {},
    }

    for row in iter_sentence_rows(CORPUS_PATH):
        open_row = int(row["open_row_index"])
        restricted_row = row["restricted_row_index"]

        if open_row in open_targets:
            metadata["open_500k"][open_row] = {
                "retrieval_row_index": open_row,
                "open_row_index": open_row,
                "restricted_row_index": (
                    int(restricted_row)
                    if restricted_row is not None
                    else None
                ),
                "sentence_key": row["sentence_key"],
                "source_doc_id": int(row["doc_id"]),
                "source_sentence_index": int(row["sentence_index"]),
                "title": row["title"],
                "sentence_text": row["sentence_text"],
                "scifact_orig": bool(row["scifact_orig"]),
            }

        if restricted_row is not None and int(restricted_row) in restricted_targets:
            restricted_row_int = int(restricted_row)
            metadata["restricted_5183"][restricted_row_int] = {
                "retrieval_row_index": restricted_row_int,
                "open_row_index": open_row,
                "restricted_row_index": restricted_row_int,
                "sentence_key": row["sentence_key"],
                "source_doc_id": int(row["doc_id"]),
                "source_sentence_index": int(row["sentence_index"]),
                "title": row["title"],
                "sentence_text": row["sentence_text"],
                "scifact_orig": True,
            }

    if set(metadata["open_500k"]) != open_targets:
        missing = sorted(open_targets - set(metadata["open_500k"]))[:10]
        raise ValueError(f"Open metadata resolution missed rows: {missing}")

    if set(metadata["restricted_5183"]) != restricted_targets:
        missing = sorted(restricted_targets - set(metadata["restricted_5183"]))[:10]
        raise ValueError(f"Restricted metadata resolution missed rows: {missing}")

    return metadata


def method_candidate_records(
    ranked: list[tuple[int, float]],
    metadata: dict[int, dict[str, Any]],
    score_field: str,
) -> list[dict[str, Any]]:
    records = []

    for rank, (row_index, score) in enumerate(ranked, start=1):
        source = metadata[int(row_index)]
        row = {
            "rank": rank,
            "retrieval_row_index": int(source["retrieval_row_index"]),
            "open_row_index": int(source["open_row_index"]),
            "restricted_row_index": source["restricted_row_index"],
            "sentence_key": str(source["sentence_key"]),
            "source_doc_id": int(source["source_doc_id"]),
            "source_sentence_index": int(source["source_sentence_index"]),
            "scifact_orig": bool(source["scifact_orig"]),
            score_field: float(score),
        }
        records.append(row)

    return records


def hybrid_candidate_records(
    fused: list[dict[str, Any]],
    metadata: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    records = []

    for final_rank, candidate in enumerate(fused, start=1):
        row_index = int(candidate["retrieval_row_index"])
        row = dict(metadata[row_index])
        row.update(
            {
                "final_rank": final_rank,
                "bm25_rank": candidate["bm25_rank"],
                "dense_rank": candidate["dense_rank"],
                "bm25_score": candidate["bm25_score"],
                "dense_score": candidate["dense_score"],
                "rrf_score": candidate["rrf_score"],
            }
        )
        records.append(row)

    return records


def compute_retrieval_metrics(
    claim_id: int,
    hybrid_records: list[dict[str, Any]],
    evidence_target: dict[str, Any],
) -> dict[str, Any]:
    top5 = hybrid_records[:5]
    top10 = hybrid_records[:10]

    top5_docs = {int(item["source_doc_id"]) for item in top5}
    top10_docs = {int(item["source_doc_id"]) for item in top10}

    top5_keys = {str(item["sentence_key"]) for item in top5}
    top10_keys = {str(item["sentence_key"]) for item in top10}

    annotated_docs = set(evidence_target["annotated_document_ids"])
    citation_keys = set(evidence_target["citation_sentence_keys"])
    pooling_keys = set(evidence_target["pooling_sentence_keys"])
    any_keys = citation_keys | pooling_keys

    has_annotated_evidence = bool(annotated_docs)

    def hit(target: set[Any], retrieved: set[Any]) -> bool | None:
        if not target:
            return None
        return bool(target & retrieved)

    def recall(target: set[Any], retrieved: set[Any]) -> float | None:
        if not target:
            return None
        return len(target & retrieved) / len(target)

    return {
        "claim_id": claim_id,
        "has_annotated_evidence": has_annotated_evidence,
        "annotated_evidence_document_count": len(annotated_docs),
        "expert_citation_rationale_count": len(citation_keys),
        "pooling_highlight_count": len(pooling_keys),
        "annotated_document_hit_at_5": hit(annotated_docs, top5_docs),
        "annotated_document_hit_at_10": hit(annotated_docs, top10_docs),
        "annotated_document_recall_at_5": recall(annotated_docs, top5_docs),
        "annotated_document_recall_at_10": recall(annotated_docs, top10_docs),
        "expert_citation_rationale_hit_at_5": hit(citation_keys, top5_keys),
        "expert_citation_rationale_hit_at_10": hit(citation_keys, top10_keys),
        "pooling_highlight_hit_at_5": hit(pooling_keys, top5_keys),
        "pooling_highlight_hit_at_10": hit(pooling_keys, top10_keys),
        "any_highlight_hit_at_5": hit(any_keys, top5_keys),
        "any_highlight_hit_at_10": hit(any_keys, top10_keys),
        "c4_successful_known_document_retrieval": (
            hit(annotated_docs, top5_docs)
        ),
        "missing_annotation_interpreted_as_unsupported": False,
    }


def summarise_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    def summarise_boolean(field: str) -> dict[str, Any]:
        applicable = [row[field] for row in metrics if row[field] is not None]
        positive = sum(bool(value) for value in applicable)
        return {
            "denominator": len(applicable),
            "positive": int(positive),
            "rate": (
                float(positive / len(applicable))
                if applicable
                else None
            ),
        }

    evidence_rows = [
        row for row in metrics
        if row["has_annotated_evidence"]
    ]

    return {
        "all_claims": len(metrics),
        "claims_with_annotated_evidence": len(evidence_rows),
        "claims_without_annotated_evidence": len(metrics) - len(evidence_rows),
        "annotated_document_hit_at_5": summarise_boolean(
            "annotated_document_hit_at_5"
        ),
        "annotated_document_hit_at_10": summarise_boolean(
            "annotated_document_hit_at_10"
        ),
        "expert_citation_rationale_hit_at_5": summarise_boolean(
            "expert_citation_rationale_hit_at_5"
        ),
        "expert_citation_rationale_hit_at_10": summarise_boolean(
            "expert_citation_rationale_hit_at_10"
        ),
        "pooling_highlight_hit_at_5_secondary": summarise_boolean(
            "pooling_highlight_hit_at_5"
        ),
        "pooling_highlight_hit_at_10_secondary": summarise_boolean(
            "pooling_highlight_hit_at_10"
        ),
        "any_highlight_hit_at_5_secondary": summarise_boolean(
            "any_highlight_hit_at_5"
        ),
        "any_highlight_hit_at_10_secondary": summarise_boolean(
            "any_highlight_hit_at_10"
        ),
        "interpretation": {
            "primary_metric": (
                "ANNOTATED_EVIDENCE_DOCUMENT_HIT_AT_5_ON_206_EVIDENCE_BEARING_CLAIMS"
            ),
            "citation_origin_highlights": "EXPERT_RATIONALE_SUBSET",
            "pooling_highlights": "SECONDARY_MODEL_PREDICTED_HIGHLIGHTS",
            "unannotated_content": "NOT_AUTOMATICALLY_UNSUPPORTED",
        },
    }


def build_output_records(
    claims: list[dict[str, Any]],
    evidence_targets: dict[int, dict[str, Any]],
    bm25_results: dict[str, list[list[tuple[int, float]]]],
    dense_results: dict[str, list[list[tuple[int, float]]]],
    hybrid_results: dict[str, list[list[dict[str, Any]]]],
    metadata: dict[str, dict[int, dict[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    metrics_by_arm: dict[str, list[dict[str, Any]]] = {}

    for arm in ARMS:
        arm_records: list[dict[str, Any]] = []
        arm_metrics: list[dict[str, Any]] = []

        for claim_index, claim in enumerate(claims):
            bm25_records = method_candidate_records(
                bm25_results[arm][claim_index],
                metadata[arm],
                "bm25_score",
            )
            dense_records = method_candidate_records(
                dense_results[arm][claim_index],
                metadata[arm],
                "dense_score",
            )
            hybrid_records = hybrid_candidate_records(
                hybrid_results[arm][claim_index],
                metadata[arm],
            )

            if len(bm25_records) != BM25_TOP_K:
                raise ValueError("BM25 output does not contain exactly 100 candidates.")
            if len(dense_records) != DENSE_TOP_K:
                raise ValueError("Dense output does not contain exactly 100 candidates.")
            if len(hybrid_records) != HYBRID_TOP_K:
                raise ValueError("Hybrid output does not contain exactly 10 candidates.")

            metric = compute_retrieval_metrics(
                claim["claim_id"],
                hybrid_records,
                evidence_targets[claim["claim_id"]],
            )
            arm_metrics.append(metric)

            arm_records.append(
                {
                    "record_id": f"{arm}_{claim['claim_id']}_hybrid_top10",
                    "retrieval_version": "SCIFACT_OPEN_FROZEN_HYBRID_RRF_V1",
                    "retrieval_arm": arm,
                    "claim_id": claim["claim_id"],
                    "claim_text": claim["claim_text"],
                    "bm25_top_100": bm25_records,
                    "dense_top_100": dense_records,
                    "hybrid_top_10": hybrid_records,
                    "c4_top_5": hybrid_records[:C4_CONTEXT_K],
                    "known_evidence_targets": evidence_targets[claim["claim_id"]],
                    "retrieval_metrics": metric,
                }
            )

        records_by_arm[arm] = arm_records
        metrics_by_arm[arm] = arm_metrics

    return records_by_arm, metrics_by_arm


def validate_output_records(
    records_by_arm: dict[str, list[dict[str, Any]]],
    metrics_by_arm: dict[str, list[dict[str, Any]]],
) -> None:
    for arm in ARMS:
        records = records_by_arm[arm]
        metrics = metrics_by_arm[arm]

        if len(records) != EXPECTED_CLAIMS:
            raise ValueError(f"{arm}: expected 279 records.")
        if len(metrics) != EXPECTED_CLAIMS:
            raise ValueError(f"{arm}: expected 279 metric rows.")

        claim_ids = [record["claim_id"] for record in records]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError(f"{arm}: duplicate claim IDs.")

        for record in records:
            if len(record["bm25_top_100"]) != 100:
                raise ValueError(f"{arm}: BM25 count invalid.")
            if len(record["dense_top_100"]) != 100:
                raise ValueError(f"{arm}: dense count invalid.")
            if len(record["hybrid_top_10"]) != 10:
                raise ValueError(f"{arm}: hybrid count invalid.")
            if len(record["c4_top_5"]) != 5:
                raise ValueError(f"{arm}: C4 count invalid.")

            hybrid_ranks = [item["final_rank"] for item in record["hybrid_top_10"]]
            if hybrid_ranks != list(range(1, 11)):
                raise ValueError(f"{arm}: hybrid ranks invalid.")

            sentence_keys = [
                item["sentence_key"]
                for item in record["hybrid_top_10"]
            ]
            if len(sentence_keys) != len(set(sentence_keys)):
                raise ValueError(f"{arm}: duplicate hybrid sentence keys.")


def run_self_test() -> dict[str, Any]:
    from rank_bm25 import BM25Okapi

    historical_bank = PROJECT_ROOT / "outputs" / "prepared_data" / "sentence_bank.jsonl"
    if not historical_bank.is_file():
        raise FileNotFoundError(historical_bank)

    rows: list[str] = []
    with historical_bank.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(str(record["sentence_text"]))
            if len(rows) >= 5000:
                break

    if len(rows) != 5000:
        raise ValueError("Self-test requires 5,000 historical sentences.")

    tokenised = [frozen_tokenize(text) for text in rows]

    query_positions = [0, 1234, 2499, 3749, 4999]
    queries = [
        tokenised[position][: min(10, len(tokenised[position]))]
        for position in query_positions
    ]
    queries.append(
        [
            tokenised[0][0],
            tokenised[0][0],
            tokenised[0][1],
        ]
    )

    reference = BM25Okapi(tokenised)

    df: dict[str, int] = {}
    total_length = 0
    all_query_terms = {term for query in queries for term in query}

    for tokens in tokenised:
        total_length += len(tokens)
        update_document_frequency(df, tokens)

    stats = finalise_bm25_statistics(
        df,
        len(tokenised),
        total_length,
        all_query_terms,
    )

    term_to_queries = build_term_to_queries(queries)
    heaps = new_bm25_heaps(len(queries))

    for row_index, tokens in enumerate(tokenised):
        update_bm25_arm_for_row(
            heaps,
            row_index,
            tokens,
            queries,
            term_to_queries,
            stats,
        )

    bm25_results = []

    for query_index, query in enumerate(queries):
        reference_scores = np.asarray(
            reference.get_scores(query),
            dtype=np.float32,
        )

        k = 100
        threshold = np.partition(reference_scores, -k)[-k]
        eligible = np.flatnonzero(reference_scores >= threshold)
        order = np.lexsort((eligible, -reference_scores[eligible]))
        reference_indices = eligible[order][:k]
        reference_ranked = [
            (int(index), float(reference_scores[index]))
            for index in reference_indices
        ]

        streaming_ranked = heap_to_ranked(heaps[query_index])

        same_indices = [
            row_index for row_index, _ in reference_ranked
        ] == [
            row_index for row_index, _ in streaming_ranked
        ]

        same_scores = np.allclose(
            np.asarray([score for _, score in reference_ranked], dtype=np.float32),
            np.asarray([score for _, score in streaming_ranked], dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )

        bm25_results.append(
            {
                "query_index": query_index,
                "same_indices": bool(same_indices),
                "same_float32_scores": bool(same_scores),
            }
        )

    if not all(
        row["same_indices"] and row["same_float32_scores"]
        for row in bm25_results
    ):
        raise AssertionError(f"BM25 streaming self-test failed: {bm25_results}")

    rng = np.random.default_rng(12345)
    corpus_vectors = rng.normal(size=(2048, 64)).astype(np.float32)
    query_vectors = rng.normal(size=(7, 64)).astype(np.float32)

    corpus_vectors /= np.linalg.norm(corpus_vectors, axis=1, keepdims=True)
    query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)

    import faiss

    global_index = faiss.IndexFlatIP(64)
    global_index.add(corpus_vectors)
    global_scores, global_indices = global_index.search(query_vectors, 100)

    dense_heaps = new_bm25_heaps(len(query_vectors))

    block_size = 257
    for start in range(0, len(corpus_vectors), block_size):
        end = min(len(corpus_vectors), start + block_size)
        candidates = faiss_block_topk(
            query_vectors,
            corpus_vectors[start:end],
            np.arange(start, end, dtype=np.int64),
        )
        update_dense_global_heaps(dense_heaps, candidates)

    dense_results = []
    for query_index in range(len(query_vectors)):
        blockwise = heap_to_ranked(dense_heaps[query_index])
        global_ranked = [
            (
                int(global_indices[query_index, position]),
                float(np.float32(global_scores[query_index, position])),
            )
            for position in range(100)
        ]

        same_indices = [
            row_index for row_index, _ in global_ranked
        ] == [
            row_index for row_index, _ in blockwise
        ]
        same_scores = np.allclose(
            np.asarray([score for _, score in global_ranked], dtype=np.float32),
            np.asarray([score for _, score in blockwise], dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )

        dense_results.append(
            {
                "query_index": query_index,
                "same_indices": bool(same_indices),
                "same_float32_scores": bool(same_scores),
            }
        )

    if not all(
        row["same_indices"] and row["same_float32_scores"]
        for row in dense_results
    ):
        raise AssertionError(f"Dense blockwise self-test failed: {dense_results}")

    synthetic_bm25 = [(0, 10.0), (1, 9.0), (2, 8.0)]
    synthetic_dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    fused = fuse_rrf_rankings(synthetic_bm25, synthetic_dense)

    if fused[0]["retrieval_row_index"] != 1:
        raise AssertionError("RRF self-test failed.")

    return {
        "status": "PASSED",
        "bm25_queries": len(bm25_results),
        "bm25_exact_float32_top100": all(
            row["same_indices"] and row["same_float32_scores"]
            for row in bm25_results
        ),
        "dense_queries": len(dense_results),
        "dense_blockwise_matches_global_faiss_random_test": all(
            row["same_indices"] and row["same_float32_scores"]
            for row in dense_results
        ),
        "rrf_self_test": True,
        "contract": {
            "bm25_top_k": BM25_TOP_K,
            "dense_top_k": DENSE_TOP_K,
            "rrf_k": RRF_K,
            "hybrid_top_k": HYBRID_TOP_K,
            "c4_context_k": C4_CONTEXT_K,
            "dense_block_sentences": DENSE_BLOCK_SENTENCES,
            "bge_revision": BGE_REVISION,
        },
    }


def execute_full_retrieval() -> None:
    validate_static_inputs()

    hostname = socket.gethostname()
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    slurm_partition = os.environ.get("SLURM_JOB_PARTITION")

    if hostname.lower() == "head":
        raise RuntimeError("Full retrieval is prohibited on the head node.")
    if not slurm_job_id:
        raise RuntimeError("Full retrieval requires a Slurm allocation.")
    if slurm_partition != "gpu":
        raise RuntimeError(
            f"Expected gpu partition, observed {slurm_partition!r}."
        )

    raw_hashes = validate_raw_hashes()
    corpus_structure = validate_corpus_structure()
    bm25_runtime = validate_bm25_runtime()

    claims = load_claims()
    evidence_targets = validate_evidence_population(claims)

    query_tokens = [
        frozen_tokenize(claim["claim_text"])
        for claim in claims
    ]
    query_terms = {
        term
        for tokens in query_tokens
        for term in tokens
    }

    print("Starting BM25 pass 1...", flush=True)
    open_stats, restricted_stats, corpus_counts = bm25_pass1(query_terms)

    if corpus_counts != corpus_structure:
        raise ValueError(
            "BM25 sentence counts do not match the validated corpus structure.\n"
            f"Structure: {corpus_structure}\nBM25 pass: {corpus_counts}"
        )

    print("Starting BM25 pass 2...", flush=True)
    bm25_results = bm25_pass2(
        query_tokens,
        open_stats,
        restricted_stats,
    )

    for arm in ARMS:
        if any(len(per_claim) != BM25_TOP_K for per_claim in bm25_results[arm]):
            raise ValueError(f"{arm}: BM25 did not produce 100 candidates/claim.")

    print("Starting dense blockwise retrieval...", flush=True)
    dense_results, dense_provenance = dense_streaming_retrieval(claims)

    for arm in ARMS:
        if any(len(per_claim) != DENSE_TOP_K for per_claim in dense_results[arm]):
            raise ValueError(f"{arm}: dense did not produce 100 candidates/claim.")

    print("Fusing BM25 and dense results with frozen RRF...", flush=True)
    hybrid_results: dict[str, list[list[dict[str, Any]]]] = {}

    for arm in ARMS:
        hybrid_results[arm] = [
            fuse_rrf_rankings(
                bm25_results[arm][claim_index],
                dense_results[arm][claim_index],
            )
            for claim_index in range(len(claims))
        ]

    print("Resolving candidate sentence metadata...", flush=True)
    metadata = resolve_candidate_metadata(
        bm25_results,
        dense_results,
        hybrid_results,
    )

    print("Building final records and retrieval metrics...", flush=True)
    records_by_arm, metrics_by_arm = build_output_records(
        claims,
        evidence_targets,
        bm25_results,
        dense_results,
        hybrid_results,
        metadata,
    )

    validate_output_records(records_by_arm, metrics_by_arm)

    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROVENANCE_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = {
        "restricted_records": RECORDS_DIR / "restricted_5183_retrieval_results.jsonl",
        "open_records": RECORDS_DIR / "open_500k_retrieval_results.jsonl",
        "restricted_metrics": RECORDS_DIR / "restricted_5183_retrieval_metrics.jsonl",
        "open_metrics": RECORDS_DIR / "open_500k_retrieval_metrics.jsonl",
        "summary": REPORTS_DIR / "notebook_27_scifact_open_retrieval_summary.json",
        "provenance": PROVENANCE_DIR / "notebook_27_retrieval_execution_provenance.json",
        "quality_gate": REPORTS_DIR / "notebook_27_retrieval_execution_quality_gate.json",
    }

    write_jsonl(output_paths["restricted_records"], records_by_arm["restricted_5183"])
    write_jsonl(output_paths["open_records"], records_by_arm["open_500k"])
    write_jsonl(output_paths["restricted_metrics"], metrics_by_arm["restricted_5183"])
    write_jsonl(output_paths["open_metrics"], metrics_by_arm["open_500k"])

    summary = {
        "summary_version": "NOTEBOOK_27_SCIFACT_OPEN_RETRIEVAL_SUMMARY_V1",
        "study_population": {
            "claims": EXPECTED_CLAIMS,
            "claims_with_annotated_evidence": EXPECTED_EVIDENCE_CLAIMS,
            "claims_without_annotated_evidence": EXPECTED_NO_EVIDENCE_CLAIMS,
        },
        "corpus": corpus_counts,
        "restricted_5183": summarise_metrics(metrics_by_arm["restricted_5183"]),
        "open_500k": summarise_metrics(metrics_by_arm["open_500k"]),
        "reporting_guardrails": {
            "primary_retrieval_metric": (
                "ANNOTATED_EVIDENCE_DOCUMENT_HIT_AT_5_ON_EVIDENCE_BEARING_CLAIMS"
            ),
            "expert_citation_rationale_metric": "HIGH_CONFIDENCE_SUBSET",
            "pooling_highlight_metric": "SECONDARY_DESCRIPTIVE_ONLY",
            "missing_annotation_means_unsupported": False,
            "candidate_12236_used_as_primary_retrieval_corpus": False,
        },
    }
    save_json(output_paths["summary"], summary)

    provenance = {
        "provenance_version": "NOTEBOOK_27_RETRIEVAL_EXECUTION_PROVENANCE_V1",
        "hostname": hostname,
        "slurm_job_id": slurm_job_id,
        "slurm_partition": slurm_partition,
        "python": sys.version,
        "raw_hashes": raw_hashes,
        "stage6_report_sha256": sha256_file(STAGE6_REPORT),
        "stage6_gate_sha256": sha256_file(STAGE6_GATE),
        "bm25_runtime": bm25_runtime,
        "bm25": {
            "candidate_depth": BM25_TOP_K,
            "k1": BM25_K1,
            "b": BM25_B,
            "epsilon": BM25_EPSILON,
            "parameter_role": "RUNTIME_LIBRARY_DEFAULTS_NOT_TUNED",
            "open_statistics": {
                key: value
                for key, value in open_stats.items()
                if key != "query_idf"
            },
            "restricted_statistics": {
                key: value
                for key, value in restricted_stats.items()
                if key != "query_idf"
            },
            "selection_tie_rule": "SCORE_DESC_ROW_INDEX_ASC",
        },
        "dense": dense_provenance,
        "rrf": {
            "k": RRF_K,
            "rank_base": 1,
            "tie_order": [
                "RRF_SCORE_DESCENDING",
                "BEST_COMPONENT_RANK_ASCENDING",
                "RETRIEVAL_ROW_INDEX_ASCENDING",
            ],
        },
        "c4_context_depth": C4_CONTEXT_K,
        "open_parameter_tuning": False,
        "dev_parameter_tuning": False,
        "candidate_12236_primary_corpus": False,
    }
    save_json(output_paths["provenance"], provenance)

    file_hashes = {
        name: sha256_file(path)
        for name, path in output_paths.items()
        if name != "quality_gate"
    }

    gate_checks = {
        "restricted_records_279": len(records_by_arm["restricted_5183"]) == 279,
        "open_records_279": len(records_by_arm["open_500k"]) == 279,
        "restricted_metrics_279": len(metrics_by_arm["restricted_5183"]) == 279,
        "open_metrics_279": len(metrics_by_arm["open_500k"]) == 279,
        "restricted_bm25_100_each": all(
            len(record["bm25_top_100"]) == 100
            for record in records_by_arm["restricted_5183"]
        ),
        "open_bm25_100_each": all(
            len(record["bm25_top_100"]) == 100
            for record in records_by_arm["open_500k"]
        ),
        "restricted_dense_100_each": all(
            len(record["dense_top_100"]) == 100
            for record in records_by_arm["restricted_5183"]
        ),
        "open_dense_100_each": all(
            len(record["dense_top_100"]) == 100
            for record in records_by_arm["open_500k"]
        ),
        "restricted_hybrid_10_each": all(
            len(record["hybrid_top_10"]) == 10
            for record in records_by_arm["restricted_5183"]
        ),
        "open_hybrid_10_each": all(
            len(record["hybrid_top_10"]) == 10
            for record in records_by_arm["open_500k"]
        ),
        "c4_5_each": all(
            len(record["c4_top_5"]) == 5
            for arm in ARMS
            for record in records_by_arm[arm]
        ),
        "evidence_denominator_206": (
            summary["open_500k"]["annotated_document_hit_at_5"]["denominator"]
            == 206
        ),
        "no_open_tuning": provenance["open_parameter_tuning"] is False,
        "no_dev_tuning": provenance["dev_parameter_tuning"] is False,
        "full_embedding_matrix_not_persisted": (
            provenance["dense"]["full_embedding_matrix_persisted"] is False
        ),
        "candidate_corpus_not_primary": (
            provenance["candidate_12236_primary_corpus"] is False
        ),
    }

    failed = [name for name, passed in gate_checks.items() if not passed]

    quality_gate = {
        "quality_gate_version": "NOTEBOOK_27_RETRIEVAL_EXECUTION_QUALITY_GATE_V1",
        "status": "PASSED" if not failed else "FAILED",
        "checks": gate_checks,
        "passed_check_count": sum(bool(value) for value in gate_checks.values()),
        "failed_check_count": len(failed),
        "failed_checks": failed,
        "output_hashes": file_hashes,
    }
    save_json(output_paths["quality_gate"], quality_gate)

    if failed:
        raise AssertionError(
            "Notebook-27 retrieval execution quality gate failed:\n- "
            + "\n- ".join(failed)
        )

    print("=" * 100, flush=True)
    print("NOTEBOOK 27 — SCIFACT-OPEN RETRIEVAL EXECUTION COMPLETE", flush=True)
    print("=" * 100, flush=True)
    print(f"Restricted annotated-document Hit@5 : {summary['restricted_5183']['annotated_document_hit_at_5']}", flush=True)
    print(f"Open annotated-document Hit@5       : {summary['open_500k']['annotated_document_hit_at_5']}", flush=True)
    print(f"Quality gate                         : PASSED", flush=True)
    print(f"Quality-gate path                    : {output_paths['quality_gate']}", flush=True)
    print(f"Quality-gate SHA-256                 : {sha256_file(output_paths['quality_gate'])}", flush=True)
    print("=" * 100, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test-only", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    validate_static_inputs()

    if args.self_test_only:
        result = run_self_test()
        print("WORKER_SELF_TEST_JSON=" + json.dumps(result, sort_keys=True))
        return

    if args.execute:
        execute_full_retrieval()
        return


if __name__ == "__main__":
    main()
