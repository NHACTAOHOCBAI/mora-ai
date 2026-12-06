from uuid import UUID
from pydantic import BaseModel, Field
from typing import List, Optional

class ChatContextItem(BaseModel):
    pageNumber: int
    text: str
    documentName: Optional[str] = None
    documentId: Optional[int] = None
    sectionPath: Optional[str] = None

class ChatHistoryItem(BaseModel):
    sender: str  # "user" or "assistant"
    text: str

class ChatRequest(BaseModel):
    request_id: UUID | None = None
    trace_enabled: bool = False
    question: str
    context: Optional[List[ChatContextItem]] = []
    history: List[ChatHistoryItem]
    chat_summary: Optional[str] = None
    space_id: Optional[int] = None
    spaceId: Optional[int] = None
    document_id: Optional[int] = None
    documentId: Optional[int] = None
    document_ids: Optional[List[int]] = None
    documentIds: Optional[List[int]] = None
    document_scope_explicit: bool = False
    document_names: dict[int, str] = Field(default_factory=dict)

class Citation(BaseModel):
    pageNumber: int
    quote: str
    documentId: Optional[int] = None
    documentName: Optional[str] = None

class ChatResponse(BaseModel):
    answerFound: bool
    answer: str
    citations: List[Citation]
    usage: List[dict] = []

class ChatSummarizeRequest(BaseModel):
    history: List[ChatHistoryItem]
    previous_summary: Optional[str] = None

class ChatSummarizeResponse(BaseModel):
    summary: str
    usage: List[dict] = []
