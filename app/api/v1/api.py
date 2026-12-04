from fastapi import APIRouter
from app.api.v1.endpoints.chat import router as chat_router
from app.api.v1.endpoints.index import router as index_router
from app.api.v1.endpoints.parse import router as parse_router
from app.api.v1.endpoints.study import router as study_router
from app.api.v1.endpoints.outline import router as outline_router
from app.api.v1.endpoints.document_summary import router as document_summary_router

api_router = APIRouter()
from app.api.v1.endpoints.benchmark import router as benchmark_router
api_router.include_router(benchmark_router, tags=["internal benchmark"])
api_router.include_router(chat_router, tags=["chat"])
api_router.include_router(index_router, tags=["index"])
api_router.include_router(parse_router, tags=["parse"])
api_router.include_router(study_router, tags=["study"])
api_router.include_router(outline_router, tags=["outline"])
api_router.include_router(document_summary_router, tags=["internal document summary"])



