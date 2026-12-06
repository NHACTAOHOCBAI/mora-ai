from typing import List, Dict, Any, Optional
from loguru import logger
from openai import OpenAI
from app.services.openai_service import embed
from app.core.config import settings
from app.core.execution_trace import event, failure
from app.core.chat_trace import trace_branch, trace_call, trace_note, trace_sources, trace_step
from app.services.vector_service import vector_store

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
    event("retrieval", mode="hybrid")
    try:
        trace_branch("hybrid", "embedding")
        query_vector = trace_call("embedding", lambda: embed(openai_client, [query], operation="retrieval_embedding")[0],
                                  lambda vector: {"count": len(vector)}, query=query[:1000], documentIds=document_ids)
    except Exception as error:
        failure("embedding", error)
        raise

    # 2. Dense Search (Qdrant) & Sparse Search (BM25)
    dense_hits = []
    if query_vector:
        trace_branch("embedding", "dense")
        dense_hits = trace_call("dense", lambda: vector_store.search_dense(
            space_id=space_id,
            query_vector=query_vector,
            limit=settings.retrieval_dense_limit,
            document_ids=document_ids
        ), lambda hits: {"count": len(hits)}, documentIds=document_ids)
    else:
        trace_note("dense", "skipped", reason="empty_embedding")

    trace_branch("embedding", "bm25")
    sparse_hits = trace_call("bm25", lambda: vector_store.search_sparse(
        space_id=space_id,
        query=query,
        limit=settings.retrieval_sparse_limit,
        document_ids=document_ids
    ), lambda hits: {"count": len(hits)}, query=query[:1000], documentIds=document_ids)

    logger.info(f"[Retrieval Agent] Tìm thấy {len(dense_hits)} Dense hits và {len(sparse_hits)} Sparse hits.")

    # 3. RRF Fusion
    if query_vector:
        trace_branch("dense", "rrf")
    trace_branch("bm25", "rrf")
    merged_candidates = trace_call("rrf", lambda: rrf_merge(dense_hits, sparse_hits, top_n=20),
                                   lambda hits: {"count": len(hits)}, count=len(dense_hits) + len(sparse_hits))
    if not merged_candidates:
        logger.warning(f"[Retrieval Agent] Không tìm thấy chunk nào trong Vector Store cho Space {space_id}.")
        return []

    # 4. Stage 2: Re-ranking với FlashRank
    active_ranker = get_ranker()
    if active_ranker and len(merged_candidates) > 1:
        rerank_trace = None
        try:
            from flashrank import RerankRequest
            passages = [
                {
                    "id": item["chunkId"],
                    "text": item.get("enrichedContent") or item.get("content", ""),
                    "meta": item
                }
                for item in merged_candidates
            ]
            rerank_request = RerankRequest(query=query, passages=passages)
            trace_branch("rrf", "rerank")
            with trace_step("rerank", count=len(merged_candidates)) as rerank_trace:
                rerank_results = active_ranker.rerank(rerank_request)
                rerank_trace.output(count=len(rerank_results))

            final_chunks = []
            for hit in rerank_results[:target_top_k]:
                meta = hit["meta"]
                meta["rerank_score"] = float(hit["score"])
                final_chunks.append(meta)

            logger.info(f"[Retrieval Agent] FlashRank Re-ranker hoàn tất. Đã chọn {len(final_chunks)} chunks tinh hoa nhất.")
            event("retrieval", rerank="applied")
            trace_branch("rerank", "pick")
            trace_note("pick", "done", count=len(final_chunks), sources=trace_sources(final_chunks))
            return final_chunks
        except Exception as e:
            logger.error(f"[Retrieval Agent] Lỗi trong quá trình FlashRank re-ranking: {e}. Sử dụng kết quả RRF.", exc_info=True)
            if rerank_trace:
                rerank_trace.note("recovered", errorType=type(e).__name__, reason="use_rrf_results")
            else:
                trace_note("rerank", "recovered", errorType=type(e).__name__, reason="use_rrf_results")

    event("retrieval", rerank="skipped_single_candidate" if len(merged_candidates) <= 1 else "unavailable_or_failed")
    final_chunks = merged_candidates[:target_top_k]
    if not active_ranker or len(merged_candidates) <= 1:
        trace_note("rerank", "skipped", reason="unavailable_or_single_candidate")
    trace_branch("rrf", "pick", reason="use_rrf_results")
    trace_note("pick", "done", count=len(final_chunks), sources=trace_sources(final_chunks))
    logger.info(f"[Retrieval Agent] Đã chọn Top {len(final_chunks)} chunks theo điểm RRF.")
    return final_chunks
