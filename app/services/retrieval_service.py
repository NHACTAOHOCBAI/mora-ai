import re
import unicodedata
from typing import List, Dict, Any, Optional
from loguru import logger
from openai import APITimeoutError, OpenAI
from app.services.openai_service import embed
from app.core.config import settings
from app.core.eval_trace import annotate_chunks, annotate_eval, annotate_eval_pages, eval_span
from app.services.document_context import DIAGRAM_LABEL
from app.services.vector_service import vector_store

_ranker = None
_TABLE_CHUNK_ID = re.compile(r"(doc_\d+_p\d+)_tbl_(\d+)")
_TABLE_UNIT_LINE = re.compile(
    r"(?:\*\*)?(?:đơn vị(?: đo| tính)?|đvt|units?)(?:\*\*)?\s*[:：]\s*(?:\*\*)?"
    r"((?:[°µ]?[^\W_]{1,12})(?:[/·^][^\W_]{1,12})*|%)(?:\*\*)?\.?\s*",
    re.IGNORECASE,
)


def _preceding_text_id(chunk_id):
    match = _TABLE_CHUNK_ID.fullmatch(chunk_id)
    if match and int(match[2]) > 1:
        return f"{match[1]}_chk_{int(match[2]) - 1}"
    return None


def _promote_captioned_tables(query, ranked, limit):
    """Keep an explicitly referenced caption together with its adjacent table."""
    if limit < 2 or len(ranked) <= limit:
        return ranked
    # The Markdown indexer emits a table before flushing the text buffer
    # containing its caption. Only use an unambiguous pair in the same section.
    def normalize(text):
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())

    label = re.compile(r"\b(?:bảng|table) \d+(?:[.-]\d+)*[a-z]?\b")
    names = set(label.findall(normalize(query)))
    if not names:
        return ranked
    # Mixed blocks may contain a complete table after an illustration.
    # Require a caption directly above a Markdown header and data row.
    if len(names) == 1 and len({hit.get("documentId") for hit in ranked}) == 1:
        embedded = []
        for hit in ranked:
            lines = [line.strip() for line in (hit.get("content") or "").splitlines() if line.strip()]
            for i in range(len(lines) - 3):
                ref = label.match(normalize(lines[i]).lstrip(" #*_"))
                if not ref or ref[0] not in names:
                    continue
                header, divider, row = lines[i + 1:i + 4]
                cells = divider.strip("|").split("|")
                if (len(cells) >= 2 and all(re.fullmatch(r":?-{3,}:?", c.strip()) for c in cells)
                        and all(len(line.strip("|").split("|")) == len(cells) for line in (header, row))):
                    embedded.append(hit)
        if len(embedded) == 1:
            hit = embedded[0]
            if hit in ranked[:limit]:
                return ranked
            remaining = [item for item in ranked if item is not hit]
            remaining.insert(limit - 1, hit)
            return remaining
    candidates = {item["chunkId"]: item for item in ranked}
    selected = {item["chunkId"] for item in ranked[:limit]}
    pairs = []
    for table in ranked[limit:]:
        if table.get("chunkType") != "TABLE":
            continue
        match = _TABLE_CHUNK_ID.fullmatch(table["chunkId"])
        if not match:
            continue
        # Page headers can split the buffer into consecutive text chunks.
        # Never cross an unseen chunk, another caption or a section boundary.
        index = int(match[2])
        while True:
            index += 1
            text = candidates.get(f"{match[1]}_chk_{index}")
            if not text or text.get("chunkType") != "TEXT" or any(
                text.get(k) != table.get(k) for k in ("documentId", "pageNumber", "sectionPath")
            ):
                break
            title = normalize(text.get("content") or "").lstrip(" #*_")
            ref = label.match(title)
            if ref:
                if ref[0] in names and text["chunkId"] in selected:
                    pairs.append((text, table))
                break
    if not pairs:
        return ranked
    # Preserve the highest ranked pair, even if its caption was last in top K.
    caption, table = min(pairs, key=lambda pair: ranked.index(pair[0]))
    others = [item for item in ranked if item is not table]
    if others[limit - 1] is caption:
        others[limit - 2], others[limit - 1] = caption, others[limit - 2]
    others.insert(limit - 1, table)
    return others


def _attach_table_units(space_id, selected):
    neighbors = {
        chunk["chunkId"]: previous
        for chunk in selected if chunk.get("chunkType") == "TABLE"
        if (previous := _preceding_text_id(chunk["chunkId"]))
    }
    if not neighbors:
        return selected
    try:
        payloads = vector_store.read_chunk_payloads(space_id, list(dict.fromkeys(neighbors.values())))
    except Exception as error:
        annotate_eval(table_units_error=type(error).__name__)
        return selected

    result = []
    for chunk in selected:
        previous = payloads.get(neighbors.get(chunk["chunkId"]), {})
        content = previous.get("content", "").strip()
        match = _TABLE_UNIT_LINE.fullmatch(content) if len(content) <= 64 else None
        section = chunk.get("sectionPath") or ""
        # Legacy indexes sometimes treat the parser's image label as a heading.
        section = section.removesuffix(f" > {DIAGRAM_LABEL}")
        if (match and previous.get("chunk_type") == "TEXT"
                and previous.get("document_id") == chunk.get("documentId")
                and previous.get("page_number") == chunk.get("pageNumber")
                and (previous.get("section_path") or "") == section):
            prefix = content + "\n"
            chunk = {**chunk, "content": prefix + chunk["content"],
                     "tableContext": {"prefix": prefix, "unit": match[1]}}
        result.append(chunk)
    annotate_eval(table_units_attached=sum("tableContext" in chunk for chunk in result))
    return result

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

def _combine_ranks(fused, reranked):
    """Balance the two rankings without comparing scores on different scales."""
    positions = {item["chunkId"]: rank for rank, item in enumerate(fused, 1)}
    scores = {
        item["chunkId"]: 1 / (10 + positions[item["chunkId"]]) + 1 / (10 + rank)
        for rank, item in enumerate(reranked, 1)
    }
    return sorted(reranked, key=lambda item: scores[item["chunkId"]], reverse=True)


def _defer_repeated_text(ranked, limit):
    """Prefer distinct passages over repeated page furniture within a document."""
    seen = {}
    primary, deferred = [], []
    for item in ranked:
        text = item.get("content") or ""
        if item.get("chunkType") == "TEXT" and text.strip():
            # Preserve word boundaries, case and digits in codes and measurements.
            key = (item["documentId"], re.sub(r"\s*:\s*", ":", " ".join(text.split())))
            if key in seen:
                deferred.append((seen[key], item))
                continue
            seen[key] = len(primary)
        primary.append(item)
    # Prefer a copy on the same page as the highest-ranked selected table or figure.
    # Move the entire hit so citations, section metadata and text stay together.
    pages = {}
    for rank, item in enumerate(primary[:limit]):
        if item.get("chunkType") in {"TABLE", "DIAGRAM"}:
            pages.setdefault((item["documentId"], item["pageNumber"]), rank)

    def page_rank(hit):
        return pages.get((hit["documentId"], hit.get("pageNumber")), limit)

    for index, item in deferred:
        if index < limit and page_rank(item) < page_rank(primary[index]):
            primary[index], item = item, primary[index]
        primary.append(item)
    return primary


def _reserve_candidates(selected, ranked, fused, agreement):
    kept = {item["chunkId"] for item in selected}
    structured_pages = {
        (item["documentId"], item["pageNumber"])
        for item in selected if item.get("chunkType") in {"TABLE", "DIAGRAM"}
    }
    # Keep one companion passage available if synthesis cannot answer from a table or figure alone.
    companion = next((
        item for item in ranked if item["chunkId"] not in kept and item.get("chunkType") == "TEXT"
        and (item["documentId"], item["pageNumber"]) in structured_pages
    ), None)
    backups = []
    if companion is not None:
        backups.append(companion)
        kept.add(companion["chunkId"])
    backups.extend(item for item in fused if item["chunkId"] in agreement - kept)
    return backups[:2]


def hybrid_retrieve(
    query: str,
    space_id: int,
    openai_client: OpenAI,
    top_k: int = None,
    document_ids: Optional[List[int]] = None,
    *,
    original_question: str = "",
    reserve: Optional[List[Dict[str, Any]]] = None,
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
    embedding_timeout = None
    try:
        query_vector = embed(openai_client, [query], operation="retrieval_embedding")[0]
    except APITimeoutError as error:
        embedding_timeout = error
        query_vector = None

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
        annotate_eval(dense_skip_reason="embedding_timeout" if embedding_timeout else "empty_embedding")

    # Anchor lexical matches to the user's wording when the task stands alone.
    lexical_query = original_question.strip() or query
    with eval_span("sparse_search", {"limit": settings.retrieval_sparse_limit}, kind="RETRIEVER"):
        annotate_eval(query_source="original" if original_question.strip() else "task")
        sparse_hits = vector_store.search_sparse(
            space_id=space_id,
            query=lexical_query,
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
        # An unavailable dense search is not proof that the document lacks evidence.
        if embedding_timeout is not None:
            raise embedding_timeout
        logger.warning(f"[Retrieval Agent] Không tìm thấy chunk nào trong Vector Store cho Space {space_id}.")
        return []

    # 4. Stage 2: Re-ranking với FlashRank
    with eval_span("ranker_lookup", {}):
        active_ranker = get_ranker()
        annotate_eval(available=active_ranker is not None)
    ranked = merged_candidates
    if active_ranker and len(merged_candidates) > 1:
        try:
            with eval_span("rerank", {"limit": target_top_k}):
                from flashrank import RerankRequest
                passages = [
                    {
                        "id": item["chunkId"],
                        "text": item.get("enrichedContent") or item.get("content", ""),
                        "meta": item
                    }
                    for item in merged_candidates
                ]
                rerank_request = RerankRequest(query=lexical_query, passages=passages)
                annotate_eval(rerank_query_source="original" if original_question.strip() else "task")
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
        ranked = _defer_repeated_text(_combine_ranks(merged_candidates, ranked), target_top_k)
        ranked = _promote_captioned_tables(lexical_query, ranked, target_top_k)
        initial = _attach_table_units(space_id, ranked[:target_top_k])
        attached = {
            _preceding_text_id(item["chunkId"]): item["tableContext"]["prefix"].strip()
            for item in initial if "tableContext" in item
        }
        redundant = {
            item["chunkId"] for item in ranked if item.get("chunkType") == "TEXT"
            and attached.get(item["chunkId"]) == (item.get("content") or "").strip()
        }
        selected = [item for item in initial if item["chunkId"] not in redundant]
        if len(selected) < len(initial):
            remaining = [item for item in ranked[target_top_k:] if item["chunkId"] not in redundant]
            selected.extend(_attach_table_units(space_id, remaining[:len(initial) - len(selected)]))
        kept = {item["chunkId"] for item in selected}
        decisions = {item["chunkId"]: "rank" if item["chunkId"] in kept else "outside_limit"
                     for item in ranked}
        decisions.update(dict.fromkeys(redundant, "unit_present_in_table"))
        annotate_chunks(ranked, decisions=decisions)
        annotate_eval_pages(selected)
        if reserve is not None:
            agreement = {hit["chunkId"] for hit in dense_hits} & {hit["chunkId"] for hit in sparse_hits}
            available = [item for item in ranked if item["chunkId"] not in redundant]
            backups = _reserve_candidates(selected, available, merged_candidates, agreement - redundant)
            reserve.extend(_attach_table_units(space_id, backups))
        return selected
