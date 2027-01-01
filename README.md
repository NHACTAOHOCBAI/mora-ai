# Mora AI Service

AI microservice của Mora, cung cấp chức năng phân tích PDF, lập chỉ mục tài liệu, truy xuất RAG và chat với OpenAI.

## Vai trò trong kiến trúc

```mermaid
flowchart LR
  FE[React Frontend] --> BE[Spring Boot Backend]
  BE -->|HTTP| AI[FastAPI AI Service\n:8000]
  AI -->|PDF parse / chat / embeddings| G[OpenAI]
  AI -->|vector + sparse retrieval| Q[(Qdrant\n:6333 / :6334)]
  BE --> PG[(PostgreSQL)]
  BE --> R2[Cloudflare R2]
```

Frontend không gọi AI Service trực tiếp. Backend chịu trách nhiệm xác thực, lưu metadata/tệp và gọi AI Service qua HTTP. AI Service sử dụng Qdrant để lưu vector/chunk và OpenAI cho parse, embedding, tạo câu trả lời và đánh giá.

## Khả năng chính

- Gửi một bản sao PDF qua OpenAI Responses API dưới dạng `input_file`, nhận Markdown theo từng trang vật lý. PDFium đếm trang. pypdf thêm hai dải lề chứa mã đầu và cuối trang trên bản sao trong bộ nhớ. Kiểm tra mã, số lượng, thứ tự và nội dung trước khi trả Markdown, không lưu mã vào chỉ mục. Mã đúng vẫn có thể đi kèm nội dung sai trang. Thử lại toàn bộ file tối đa một lần khi lỗi tạm thời hoặc đầu ra thiếu trang. Nếu tài liệu vượt giới hạn của model, yêu cầu có thể thất bại. Không tự chuyển sang ảnh.
- Semantic chunking, tạo embedding và index tài liệu vào Qdrant.
- Hybrid retrieval (dense + BM25), rerank bằng FlashRank và trả citation cho chat.
- Chat, tóm tắt chat và đánh giá faithfulness.
- Tạo flashcard/quiz phục vụ bộ ôn tập trong Space.

```text
app/
├── api/v1/endpoints/  # Endpoint chat, parse và index
├── core/              # Settings từ biến môi trường
├── schemas/           # Pydantic request/response model
└── services/          # Parse, chunking, vector, retrieval và chat
```

## Kiến trúc chatbot

AI Service triển khai chatbot theo mô hình điều phối nhiều agent. Backend truyền câu hỏi, lịch sử, bản tóm tắt, không gian, document được chọn; service trả về `answerFound`, `answer` và `citations`. Backend cung cấp API key và model qua cấu hình runtime do Admin quản lý.

```mermaid
sequenceDiagram
  participant U as Người dùng
  participant FE as Frontend
  participant BE as Backend
  participant AI as AI Service
  participant R as Router Agent
  participant Q as Qdrant + BM25
  participant G as OpenAI
  participant E as Evaluator Agent
  participant WS as STOMP

  U->>FE: Đặt câu hỏi trong space
  FE->>BE: POST /api/chat/space (JWT, history, documentIds)
  BE-->>WS: Broadcast AI_QUERY
  BE->>AI: POST /api/chat (context, history, summary)
  AI->>R: Phân loại RAG hoặc GENERAL
  alt RAG
    AI->>G: Tạo embedding cho câu hỏi
    AI->>Q: Dense search + BM25 search
    Q-->>AI: Candidate chunks
    AI->>AI: RRF fusion và FlashRank rerank
    AI->>G: Synthesis theo context
    AI->>E: Kiểm định faithfulness
    E-->>AI: Đủ căn cứ, cần sửa hoặc thiếu bằng chứng
  else GENERAL
    AI->>G: General chat
  end
  AI-->>BE: answerFound, answer, citations
  BE-->>WS: Broadcast AI_RESPONSE
  WS-->>FE: Hiển thị kết quả và nguồn
```

### Các agent và dữ liệu đi qua chúng

| Thành phần | Đầu vào | Xử lý | Đầu ra |
| --- | --- | --- | --- |
| Router Agent | Câu hỏi, tối đa 12 message gần nhất, chat summary | OpenAI phân loại ý định `RAG` hoặc `GENERAL` | Nhánh xử lý, phạm vi tài liệu và kế hoạch tìm căn cứ cho RAG. |
| Retrieval Agent | Câu hỏi, `spaceId`, `documentIds` tùy chọn | Tạo query embedding; truy vấn dense ở Qdrant và sparse BM25; RRF hợp nhất; FlashRank chọn top-K | Context chunk gồm nội dung, tài liệu, trang và section. |
| Synthesis Agent | Câu hỏi, context, history, summary | OpenAI tạo câu trả lời và trích dẫn từ bằng chứng đã chọn | Câu trả lời RAG có citation theo tài liệu/trang. |
| Evaluator Agent | Answer và context đã chọn | OpenAI chấm faithfulness và phát hiện hallucination | Kết quả kiểm tra và các ý cần bổ sung hoặc sửa. |
| General Chat Agent | Câu hỏi, history, summary | OpenAI trả lời kiến thức chung, không dựa vào document | Câu trả lời không citation. |

### Luồng RAG chi tiết

1. Router chọn `RAG` khi câu hỏi liên quan tới kiến thức/tài liệu; người dùng có thể giới hạn phạm vi bằng `documentIds`.
2. Router có thể chia câu hỏi thành tối đa bốn việc tìm căn cứ. Retrieval dùng embedding model đã cấu hình trên Admin để embed câu hỏi, tìm vector trong collection OpenAI và từ khóa qua BM25.
3. Reciprocal Rank Fusion (RRF) hợp nhất hai tập kết quả thành tối đa 20 candidate. FlashRank rerank candidate và trả `RETRIEVAL_TOP_K` chunk tốt nhất; nếu FlashRank lỗi, thứ hạng RRF là phương án dự phòng.
4. Synthesis Agent chỉ dẫn OpenAI trả lời bám sát context và trả citation có `documentId`, `documentName`, `pageNumber` và quote. AI Service gộp citation trùng tài liệu/trang trước khi trả về Backend.
5. Service có thể đọc thêm trang qua backend và sửa câu trả lời khi phát hiện ý thiếu căn cứ. Thời gian còn lại của request giới hạn các bước bổ sung.

### Fallback và quản lý hội thoại

- Nếu Router chọn `GENERAL`, chatbot trả lời bằng General Chat ngay, không có citation.
- Khi phạm vi tài liệu chưa rõ, service có thể yêu cầu làm rõ. Khi thiếu bằng chứng, service báo giới hạn của tài liệu và có thể trả `answerFound=false`.
- Prompt chỉ dùng tối đa 12 message lịch sử gần nhất, cùng chat summary do Backend cung cấp. Backend tạo/cập nhật summary sau mỗi 6 phản hồi assistant để giữ context dài hạn mà không phải gửi toàn bộ lịch sử.
- Khi nhà cung cấp gặp lỗi, API trả lỗi dịch vụ. Khi `RETRIEVAL_ENABLED=false`, chat dùng nội dung trang do backend cung cấp.
- Khi kiểm tra câu thiếu nguồn, đối chiếu tài liệu được chọn, trang trong context cuối và trang có trong `citations`.

Admin cấu hình model qua backend. Các tham số retrieval nằm trong cấu hình AI Service. Để biết cơ chế lưu lịch sử, phân quyền và broadcast, xem [README Backend](../mora-backend/README.md#điều-phối-chatbot).

## API

Service chạy dưới prefix `/api`:

| Endpoint | Chức năng |
| --- | --- |
| `POST /api/chat` | Tạo phản hồi chat RAG/OpenAI. |
| `POST /api/chat/summarize` | Tóm tắt lịch sử chat. |
| `POST /api/index` | Chunk, embed và index trang tài liệu vào Qdrant. |
| `POST /api/parse` | Phân tích tệp PDF. |
| `POST /api/study/generate` | Sinh flashcard và câu hỏi quiz từ tài liệu đã chọn. |
| `POST /api/outline`, `POST /api/document-summary` | Tạo dàn ý và tóm tắt tài liệu. |
| `POST /api/config/validate` | Kiểm tra cấu hình AI. |
| `GET /health` | Liveness endpoint công khai, không gọi OpenAI/Qdrant. |

Tài liệu tương tác theo schema hiện hành có tại `http://localhost:8000/docs`; ReDoc có tại `http://localhost:8000/redoc`.

## Yêu cầu

- Python 3.11+ (Docker image dùng Python 3.11).
- Qdrant, mặc định `localhost:6333` và gRPC `6334`.
- OpenAI API key và model do quản trị viên cấu hình qua backend.

Khởi động Qdrant bằng Docker Compose ở repo Backend:

```bash
cd ../mora-backend
docker compose up -d qdrant
cd ../mora-ai
```

## Cấu hình môi trường

Sao chép `.env.example` thành `.env` trong `mora-ai`, rồi đặt `AI_SERVICE_INTERNAL_KEY` trùng với Backend. Sau đó cấu hình OpenAI trong trang Admin; AI service không đọc provider key, model hoặc bảng giá từ `.env`.
Key không nằm trong frontend hoặc request HTTP từ trình duyệt.

| Biến | Mặc định | Mục đích |
| --- | --- | --- |
| `AI_SERVICE_INTERNAL_KEY` | Bắt buộc | Secret để AI service đọc cấu hình Admin |
| `OPENAI_TIMEOUT` | `60` | Timeout mỗi lần gọi, giây |
| `OPENAI_MAX_RETRIES` | `2` | Số lần SDK thử lại tối đa |
| `RETRIEVAL_ENABLED` | `false` | Chỉ bật sau khi lập lại chỉ mục thành công |

Giữ cấu hình Qdrant (`QDRANT_HOST`, `QDRANT_PORT` hoặc `QDRANT_URL`, `QDRANT_API_KEY`) tại service này.
Không commit `.env`. Giữ AI Service trong mạng nội bộ; frontend chỉ gọi backend có xác thực.

Khi xử lý request cần model, AI đọc cấu hình runtime từ `GET /api/internal/ai-settings/runtime` với header `X-AI-Service-Key`. Nếu không đọc được cấu hình, kiểm tra `BACKEND_URL`, khóa nội bộ ở hai service và cấu hình Admin.

**Trace cho eval.** Cài thêm `requirements-eval.txt` trong môi trường Python của AI. Trước khi khởi động lại service, đặt `EVAL_SPACE_ID` theo mapping của runner, `EVAL_CAPTURE_DIR` tới thư mục capture dùng chung và `EVAL_OTLP_ENDPOINT` tới Phoenix. Xem thứ tự cấu hình ở [README Eval](../eval/README.md).

Có thể điều chỉnh `RETRIEVAL_TOP_K`, `RETRIEVAL_DENSE_LIMIT` và `RETRIEVAL_SPARSE_LIMIT` khi cần tinh chỉnh retrieval.

## Chuyển chỉ mục sang OpenAI

1. Tạm ngừng nhận chat/tải tài liệu trong thời gian bảo trì. Đảm bảo cấu hình OpenAI hợp lệ trên Admin và `RETRIEVAL_ENABLED=false`.
2. Khởi động backend với `AI_REINDEX_ON_STARTUP=true`. Tác vụ đọc nội dung trang đã lưu của tài liệu `READY`, `INDEXING`, `FAILED`, tạo embedding và ghi vào `mora_chunks_openai_v1`. Không đọc lại PDF hay sửa hội thoại. Tài liệu chưa có trang lưu sẽ báo thất bại, cần xử lý lại tài liệu đó.
3. Kiểm tra log `OpenAI reindex complete: success=..., failed=0`. Nếu có lỗi, backend không hoàn tất startup; sửa lỗi rồi chạy lại. ID chunk ổn định, chunk cũ không còn trong tài liệu được dọn sau khi ghi chunk mới thành công.
4. Đặt lại `AI_REINDEX_ON_STARTUP=false`; bật `RETRIEVAL_ENABLED=true`, khởi động lại AI Service/backend rồi mở lại ứng dụng. Cài đặt mới chưa có tài liệu vẫn thực hiện bước kiểm tra với tổng 0 tài liệu.

Collection cũ được giữ nguyên. Không tự xóa collection khi sai kích thước; không dùng chung vector của hai nhà cung cấp. BM25 được dựng lại từ collection OpenAI khi cần sau khi restart. Nếu đổi embedding model lần nữa, cần một collection mới và quy trình lập lại chỉ mục tương ứng.
Các bảng cấu hình AI cá nhân cũ được giữ nguyên trong database nhưng không còn được sử dụng.

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Các kiểm thử dùng mock OpenAI và Qdrant in-memory, không tốn phí API.

## Chạy local

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Kiểm tra nhanh:

```bash
curl http://localhost:8000/health
```

## Chạy bằng Docker

```bash
docker build -t mora-ai .
docker run --env-file .env -p 8000:8000 mora-ai
```

## Health check và Docker Compose

Dockerfile dùng `PORT` (mặc định `8000`) cho cả Uvicorn và probe `GET /health`. Probe xác nhận tiến trình HTTP đang phục vụ. Xem [cấu hình triển khai](../deploy/README.md).

Khi chạy container, đặt `QDRANT_URL` hoặc `QDRANT_HOST` phù hợp với mạng Docker; `localhost` bên trong container không trỏ về máy host.

## Tích hợp Backend

Backend mặc định gọi service tại `http://localhost:8000`; thay đổi bằng `AI_SERVICE_URL` trong `.env` của Backend. Hướng dẫn chạy toàn bộ stack có tại [`../mora-backend/README.md`](../mora-backend/README.md).

## Repository liên quan

- [Mora Frontend](../mora-frontend/README.md): web client, Space và khu quản trị.
- [Mora Backend](../mora-backend/README.md): REST API, xác thực, WebSocket và điều phối dữ liệu.
- [Cấu hình triển khai](../deploy/README.md): chạy toàn bộ stack bằng Docker Compose.
