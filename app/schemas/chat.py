from uuid import UUID
from pydantic import AfterValidator, BaseModel, Field
from typing import Annotated, List, Optional

# PostgreSQL text cannot store NUL. Keep adjacent tokens separate.
ChatText = Annotated[str, AfterValidator(lambda text: text.replace("\x00", " "))]

class ChatHistoryItem(BaseModel):
    sender: str  # "user" or "assistant"
    text: str

class ChatRequest(BaseModel):
    request_id: UUID | None = None
    progress_id: UUID | None = None
    question: str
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
    user_id: Optional[int] = None
    page_access_token: Optional[str] = None

class Citation(BaseModel):
    pageNumber: int
    quote: str
    documentId: Optional[int] = None
    documentName: Optional[str] = None

class ChatResponse(BaseModel):
    answerFound: bool
    answer: ChatText
    citations: List[Citation]
    usage: List[dict] = []

class ChatSummarizeRequest(BaseModel):
    history: List[ChatHistoryItem]
    previous_summary: Optional[str] = None

class ChatSummarizeResponse(BaseModel):
    summary: ChatText
    usage: List[dict] = []
