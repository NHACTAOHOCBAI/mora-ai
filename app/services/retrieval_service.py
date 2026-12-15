from typing import List, Dict, Any, Optional
from loguru import logger
from openai import OpenAI
from app.services.openai_service import embed
from app.core.config import settings
from app.core.eval_trace import annotate_chunks, annotate_eval, annotate_eval_pages, eval_span
from app.services.vector_service import vector_store
from app.services.table_evidence import attach_table_context, match_table, select_evidence
from app.services.diagram_evidence import FIGURE

_ranker = None

def get_ranker():
    global _ranker
    if _ranker is None:
        try:
            from flashrank import Ranker
            _ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")
            logger.info("Khởi tạo FlashRank Re-ranker (ms-marco-TinyBERT-L-2-v2) thành công!")
        except Exception as e:
            logger.warning(f"Không thể khởi tạo FlashRank: {e}. Sẽ sử dụng RRF scoring dự phòng.")
            annotate_eval(status="error", error_type=type(e).__name__, reason="ranker_unavailable")
            _ranker = False
    return _ranker if _ranker is not False else None


def rrf_merge(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    k: int = 60,
    top_n: int = 20
) -> List[Dict[str, Any]]:
    """Hợp nhất kết quả Dense và Sparse bằng Reciprocal Rank Fusion (RRF)."""
    scores: Dict[str, float] = {}
    item_map: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(dense_results):
        chunk_id = item["chunkId"]
        scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (k + rank + 1))
        item_map[chunk_id] = item

    for rank, item in enumerate(sparse_results):
        chunk_id = item["chunkId"]
        scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (k + rank + 1))
        if chunk_id not in item_map:
            item_map[chunk_id] = item

    # Sắp xếp theo điểm RRF giảm dần
    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_n]
    merged = []
    for cid in sorted_ids:
        item = item_map[cid]
        item["rrf_score"] = scores[cid]
        merged.append(item)
    return merged

def retain_consensus_text(selected, protected, merged, ranked, dense, sparse, limit):
    """Reserve at most one slot for a top text hit supported by both searches."""
    if limit < 2 or not merged or not selected or protected:
        return None
    leader = merged[0]
    cid = leader["chunkId"]
    if leader.get("chunkType") != "TEXT" or any(x["chunkId"] == cid for x in selected):
        return None
    for hits in (dense, sparse):
        if not any(x["chunkId"] == cid for x in hits[:limit]):
            return None
    if cid not in (dense[0]["chunkId"], sparse[0]["chunkId"]):
        return None
    candidate = next((x for x in ranked if x["chunkId"] == cid), None)
    if candidate is None:
        return None
    # Only replace the last text slot. Leave diagram and table selections intact.
    if len(selected) < 2 or selected[-1].get("chunkType") != "TEXT":
        return None
    selected[-1] = candidate
    return cid


def retain_text_in_diagram_heavy_context(selected, protected, merged, dense, sparse, limit):
    """Keep two corroborated text hits when reranking returns mostly diagrams."""
    if protected or len(selected) < 5 or sum(x.get("chunkType") == "DIAGRAM" for x in selected) < 4:
        return set()
    shared = {x["chunkId"] for x in dense[:limit]} & {x["chunkId"] for x in sparse[:limit]}
    kept = {x["chunkId"] for x in selected}
    candidates = [x for x in merged[:2] if x.get("chunkType") == "TEXT"
                  and x["chunkId"] in shared and x["chunkId"] not in kept]
    slots = [i for i in range(len(selected) - 1, 0, -1) if selected[i].get("chunkType") == "DIAGRAM"]
    retained = set()
    for index, candidate in zip(slots, candidates):
        selected[index] = candidate
        retained.add(candidate["chunkId"])
    return retained


def hybrid_retrieve(
    query: str,
    space_id: int,
    openai_client: OpenAI,
    top_k: int = None,
    document_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Quy trình Two-Stage Hybrid Search & Re-ranking:
    1. Tạo Dense Vector cho câu hỏi qua OpenAI Embedding Model.
    2. Tìm kiếm đồng thời Dense (Qdrant) và Sparse (BM25), có thể lọc theo document_ids.
    3. Hợp nhất bằng Reciprocal Rank Fusion (RRF).
    4. Re-rank bằng FlashRank để chọn ra Top-K chunks tối ưu nhất.
    """
    if not settings.retrieval_enabled:
        raise RuntimeError("Chỉ mục OpenAI chưa sẵn sàng. Vui lòng thử lại sau.")
    target_top_k = top_k or settings.retrieval_top_k
    logger.info("[Retrieval Agent] Bắt đầu Two-Stage Hybrid Search cho Space {} (docs: {})",
                space_id, document_ids)

    # 1. Tạo Query Vector
    query_vector = embed(openai_client, [query], operation="retrieval_embedding")[0]

    # 2. Dense Search (Qdrant) & Sparse Search (BM25)
    dense_hits = []
    if query_vector:
        with eval_span("dense_search", {"limit": settings.retrieval_dense_limit}, kind="RETRIEVER"):
            dense_hits = vector_store.search_dense(
                space_id=space_id,
                query_vector=query_vector,
                limit=settings.retrieval_dense_limit,
                document_ids=document_ids
            )

            annotate_eval_pages(dense_hits)
            annotate_chunks(dense_hits, "score")
    else:
        annotate_eval(dense_skip_reason="empty_embedding")

    with eval_span("sparse_search", {"limit": settings.retrieval_sparse_limit}, kind="RETRIEVER"):
        sparse_hits = vector_store.search_sparse(
            space_id=space_id,
            query=query,
            limit=settings.retrieval_sparse_limit,
            document_ids=document_ids
        )

        annotate_eval_pages(sparse_hits)
        annotate_chunks(sparse_hits, "score")

    logger.info(f"[Retrieval Agent] Tìm thấy {len(dense_hits)} Dense hits và {len(sparse_hits)} Sparse hits.")

    # 3. RRF Fusion
    with eval_span("rrf_merge", {}):
        allowed = set(document_ids) if document_ids is not None else None
        merged_candidates = [item for item in rrf_merge(dense_hits, sparse_hits, top_n=20)
                             if allowed is None or item["documentId"] in allowed]
        annotate_eval_pages(merged_candidates)
        annotate_chunks(merged_candidates, "rrf_score")
    if not merged_candidates:
        logger.warning(f"[Retrieval Agent] Không tìm thấy chunk nào trong Vector Store cho Space {space_id}.")
        return []

    # 4. Stage 2: Re-ranking với FlashRank
    with eval_span("ranker_lookup", {}):
        active_ranker = get_ranker()
        annotate_eval(available=active_ranker is not None)
    matches = {item["chunkId"]: match for item in merged_candidates
               if (match := match_table(query, item)) is not None}
    ranked = merged_candidates
    if active_ranker and len(merged_candidates) > 1:
        try:
            with eval_span("rerank", {"limit": target_top_k}):
                from flashrank import RerankRequest
                passages = [
                    {
                        "id": item["chunkId"],
                        "text": (matches[item["chunkId"]].passage if item["chunkId"] in matches
                                 else item.get("enrichedContent") or item.get("content", "")),
                        "meta": item
                    }
                    for item in merged_candidates
                ]
                rerank_request = RerankRequest(query=query, passages=passages)
                rerank_results = active_ranker.rerank(rerank_request)

                ranked = [dict(hit["meta"], rerank_score=float(hit["score"])) for hit in rerank_results]
                annotate_chunks(ranked, "rerank_score")
                annotate_eval_pages(ranked[:target_top_k])
        except Exception as e:
            annotate_eval(rerank_fallback="rerank_error")
            logger.error(f"[Retrieval Agent] Lỗi trong quá trình FlashRank re-ranking: {e}. Sử dụng kết quả RRF.", exc_info=True)

    else:
        annotate_eval(rerank_fallback="too_few_candidates" if active_ranker else "ranker_unavailable")

    with eval_span("context_selection", {"limit": target_top_k}, kind="RETRIEVER"):
        selected, protected = select_evidence(query, ranked, matches, target_top_k)
        consensus = retain_consensus_text(selected, protected, merged_candidates, ranked,
                                          dense_hits, sparse_hits, target_top_k)
        retained_text = set()
        if not FIGURE.search(query):
            retained_text = retain_text_in_diagram_heavy_context(
                selected, protected, merged_candidates, dense_hits, sparse_hits, target_top_k)
        kept = {item["chunkId"] for item in selected}
        decisions = {}
        for item in ranked:
            cid = item["chunkId"]
            if cid in protected:
                decisions[cid] = "table_match"
            elif cid == consensus:
                decisions[cid] = "rrf_consensus"
            elif cid in retained_text:
                decisions[cid] = "rrf_text_coverage"
            elif cid in kept:
                decisions[cid] = "rank"
            elif cid in matches:
                decisions[cid] = "lower_table_priority"
            else:
                decisions[cid] = "outside_limit"
        annotate_chunks(ranked, decisions=decisions)
        annotate_eval_pages(selected)
        chunks = vector_store.bm25_store.get(space_id, {}).get("chunks", [])
        enriched = attach_table_context(selected, chunks, space_id)
        # Mark a query-specific match on a copy, never on the shared index.
        return [dict(item, tableMatch=True) if item["chunkId"] in protected else item
                for item in enriched]
