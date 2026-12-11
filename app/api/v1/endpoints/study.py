import json
from fastapi import APIRouter, HTTPException
from app.schemas.study import StudyGenerateRequest, StudyGenerateResponse
from app.services.openai_service import get_client, generate, AI_ERROR, AI_CONFIGURATION_ERROR
from app.core.runtime_config import RuntimeConfigurationError
from app.services.vector_service import vector_store
from app.core.config import settings
from app.core.usage_tracking import collect_usage
from app.services.document_context import verified_citations

router = APIRouter()


def _section_key(row):
    path = " > ".join(part.strip() for part in (row.get("sectionPath") or "").split(">") if part.strip())
    return path or f"Trang {row['pageNumber']}"


def _spread_sections(rows, limit=8):
    """Choose chunks round-robin across sections, preserving page order."""
    sections = {}
    for row in sorted(rows, key=lambda item: item["pageNumber"]):
        sections.setdefault(_section_key(row), []).append(row)
    selected = []
    while len(selected) < limit and any(sections.values()):
        for items in sections.values():
            if items and len(selected) < limit:
                selected.append(items.pop(0))
    return selected


def _allocate_section_targets(rows, count):
    sections = {}
    for row in rows:
        sections.setdefault((row["documentId"], _section_key(row)), 0)
        sections[(row["documentId"], _section_key(row))] += len(row["text"])
    ranked = sorted(sections, key=lambda key: sections[key], reverse=True)
    targets = {key: 0 for key in ranked}
    for index in range(count):
        targets[ranked[index % len(ranked)]] += 1
    return targets

@router.post('/study/generate', response_model=StudyGenerateResponse)
def generate_study_set(request: StudyGenerateRequest):
    try:
        with collect_usage() as usage:
            chunks = vector_store.sample_chunks(request.spaceId, request.documentIds, per_document=8)
            if chunks:
                context_rows = [
                    {"documentId": c["documentId"], "documentName": c["documentName"], "pageNumber": c["pageNumber"], "sectionPath": c.get("sectionPath") or "", "text": c.get("content") or c.get("enrichedContent") or ""}
                    for c in chunks
                ]
                # Qdrant scroll order is unspecified; sort and spread across the
                # available chapter/section paths rather than taking arbitrary chunks.
                context_rows = [row for doc_id in request.documentIds
                                for row in _spread_sections([r for r in context_rows if r["documentId"] == doc_id])]
            else:
            # The database pages remain a reliable source if Qdrant was reset or
            # indexing is temporarily unavailable. Keep the prompt bounded and
            # sample pages across each selected document.
                grouped = {doc_id: [] for doc_id in request.documentIds}
                for item in request.context:
                    if item.documentId in grouped and item.text.strip():
                        grouped[item.documentId].append(item)
                context_rows = []
                for doc_id in request.documentIds:
                    pages = grouped[doc_id]
                    step = max(1, len(pages) // 8)
                    context_rows.extend({"documentId": p.documentId, "documentName": p.documentName, "pageNumber": p.pageNumber, "sectionPath": "", "text": p.text} for p in pages[::step][:8])
                if not context_rows:
                    raise HTTPException(status_code=422, detail='Tài liệu được chọn không có nội dung để tạo bộ ôn tập.')
            context = '\n---\n'.join(
                f"TÀI LIỆU id={c['documentId']}, tên={c['documentName']}, mục={_section_key(c)}, trang={c['pageNumber']}\n{c['text']}"
                for c in context_rows
            )
            targets = _allocate_section_targets(context_rows, request.cardCount + 5)
            coverage = "\n".join(f"- Tài liệu {doc_id}, mục {section}: khoảng {amount} câu"
                                  for (doc_id, section), amount in targets.items() if amount)
            instruction = f"""Bạn tạo nội dung ôn tập tiếng Việt chỉ dựa trên ngữ cảnh tài liệu.
Trả đúng JSON schema. Tạo chính xác số flashcard được yêu cầu và chính xác 5 câu trắc nghiệm.
Flashcard: mặt trước là câu hỏi/khái niệm, mặt sau trả lời rõ ràng. Quiz có đúng 4 lựa chọn, một đáp án đúng.
Không bịa thông tin. Mỗi mục phải có citation với documentId, documentName, pageNumber và quote ngắn xuất hiện nguyên văn trong ngữ cảnh.
Trước khi viết câu hỏi, xác định các ý cốt lõi trong từng chương/mục. Phân bố tổng số câu theo phân bổ gợi ý bên dưới; không lặp lại cùng một ý ở nhiều câu. Nếu mục không có đủ căn cứ, chuyển câu sang mục khác có nội dung.
Tiêu đề ngắn gọn, mô tả chủ đề chung của bộ tài liệu."""
            prompt = f"Số flashcard: {request.cardCount}; số câu quiz: 5\nPHÂN BỔ THEO MỤC:\n{coverage}\n\nNGỮ CẢNH:\n{context}"
            response = generate(get_client(), settings.openai_model, prompt, instruction, StudyGenerateResponse, operation="study_generation")
            result = StudyGenerateResponse.model_validate(json.loads(response))
            # Require every generated item to cite a quote that appears on the
            # cited page in the exact context supplied to the model.
            citations = [item.citation.model_dump() for item in [*result.flashcards, *result.quizQuestions]]
            verified = verified_citations(citations, context_rows)
            if len(verified) != len(citations):
                raise HTTPException(status_code=503, detail=AI_ERROR)
            verified_by_key = {
                (item["documentId"], item["pageNumber"], " ".join(item["quote"].split())): item
                for item in verified
            }
            for item in [*result.flashcards, *result.quizQuestions]:
                key = (item.citation.documentId, item.citation.pageNumber, " ".join(item.citation.quote.split()))
                source = verified_by_key[key]
                item.citation.documentName = source["documentName"]
                item.citation.quote = source["quote"]
            return {**result.model_dump(), "usage": usage}
    except HTTPException:
        raise
    except RuntimeConfigurationError:
        raise HTTPException(status_code=503, detail=AI_CONFIGURATION_ERROR) from None
    except Exception:
        raise HTTPException(status_code=503, detail=AI_ERROR) from None
