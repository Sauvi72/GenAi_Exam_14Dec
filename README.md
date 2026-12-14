# Project 1: University Academic & Hostel Policy Advisor

A Retrieval-Augmented Generation (RAG) system built over the **Mirai School of Technology Academic & Hostel Policy Handbook** (`mirai_academic_and_hostel_handbook_50p.pdf`, 50 pages). It answers student policy queries with strict grounding, page/chunk source references, and `[not found]` handling when information is absent from the handbook.

---

## RAG Architecture & Workflow

```mermaid
flowchart TD
    subgraph ENV["Configuration & Secrets (config.py + .env)"]
        K["GEMINI_API_KEY via python-dotenv"]
        CFG["Parameters: CHUNK_SIZE=1000, OVERLAP=150, TOP_K=5"]
    end

    subgraph INGEST["1. Offline Ingestion & Persistence (ingest.py)"]
        PDF["mirai_academic_and_hostel_handbook_50p.pdf (50 Pages)"]
        LOAD["pypdf.PdfReader: Extract text per page (Pages 1-50)"]
        CHUNK["chunk_text(): Overlapping chunks with boundary split -> 100 chunks"]
        META["Attach IDs & Metadata: page_X_chunk_Y, page, chunk_index"]
        EMB["Gemini Embeddings: gemini-embedding-001 (batches of 50, 429 retry)"]
        DB[("ChromaDB PersistentClient at ./chroma_db (cosine space)")]

        PDF --> LOAD --> CHUNK --> META --> EMB --> DB
    end

    subgraph QUERY["2. Online Retrieval & Strict Grounding (rag.py / main.py)"]
        Q["User Question: answer(question: str)"]
        CHECK{"Persisted ChromaDB populated?"}
        RELOAD["Reload ./chroma_db without re-embedding"]
        QEMB["Embed Question via gemini-embedding-001"]
        RET["Similarity Search (Top-K=5 chunks + metadata)"]
        LLM["Gemini Generation: gemini-3.5-flash-lite (temperature=0.0, GroundedAnswer JSON)"]
        FOUND{"Answer explicitly in retrieved context?"}
        OUT_OK["Return {answer: crisp response, sources: Page X (page_X_chunk_Y)}"]
        OUT_NF["Return {answer: [not found], sources: []}"]

        Q --> CHECK
        CHECK -- "Yes" --> RELOAD --> QEMB
        CHECK -- "No" --> INGEST
        DB -. "Persisted Vectors" .-> RELOAD
        QEMB --> RET
        DB -. "Top-5 Chunks" .-> RET
        RET --> LLM --> FOUND
        FOUND -- "Yes" --> OUT_OK
        FOUND -- "No" --> OUT_NF
    end

    ENV -.-> INGEST
    ENV -.-> QUERY
```

---

## Implementation Details

1. **PDF Ingestion (`ingest.py`)**: Uses `pypdf.PdfReader` to extract text page by page from `mirai_academic_and_hostel_handbook_50p.pdf`, preserving 1-indexed page numbers.
2. **Text Chunking (`ingest.py`)**: Splits each page into overlapping chunks (`CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 150`), breaking on newline or word boundaries when possible. Each chunk is assigned a deterministic ID (`page_<p>_chunk_<i>`) and metadata (`page`, `chunk_index`, `chunk_id`).
3. **Embedding Generation (`ingest.py`)**: Generates embeddings via Google's `google-genai` SDK (`gemini-embedding-001`) in batches of 50 with automatic retry backoff on `429 RESOURCE_EXHAUSTED`.
4. **ChromaDB Persistence (`ingest.py`, `config.py`)**: Uses `chromadb.PersistentClient(path="./chroma_db")` with `hnsw:space = "cosine"`. On subsequent runs, `build_or_load_collection(force_rebuild=False)` reloads the existing 100-chunk collection from disk without re-generating embeddings.
5. **Required Function (`rag.py`)**: Implements `answer(question: str) -> dict` returning `{"answer": <str>, "sources": [<page_or_chunk_id>, ...]}`. Uses `gemini-3.5-flash-lite` at `temperature=0.0` with a strict system prompt and structured JSON schema (`GroundedAnswer`) so answers rely exclusively on retrieved context and return `{"answer": "[not found]", "sources": []}` when unsupported.
6. **Environment Variables (`.env`)**: API credentials (`GEMINI_API_KEY`) are loaded from `.env` via `python-dotenv` and excluded from Git via `.gitignore` (see `.env.example`).

---

## Setup & Usage

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Configure environment variable
cp .env.example .env
# Edit .env and set GEMINI_API_KEY

# 3. Ingest PDF into persisted ChromaDB
.venv/bin/python ingest.py

# 4. Run all 5 assessment questions
.venv/bin/python main.py

# 5. Ask a custom question
.venv/bin/python main.py -q "What is the minimum attendance required for final exams?"

# 6. Run automated tests
.venv/bin/pytest -v
```

---

## Assessment Questions: Expected vs. Actual Generated Answers

| # | Question | Expected Answer (from PDF) | Actual Generated Answer | Source References |
|---|----------|----------------------------|-------------------------|-------------------|
| **Q1** | I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination? | **4 marks** (60%–74.99% tier); **not eligible / strictly debarred** from the Final Exam because 72% is below the mandatory 75% threshold (unless condoned via an approved medical exemption buffer up to 15%). *(Page 7)* | You will receive 4 marks in the attendance evaluation tier. However, because 72% is below the mandatory 75% eligibility threshold, you are strictly debarred (not eligible) from appearing in the Final Exam for that subject unless condoned via an approved medical exemption buffer (up to 15%). | `Page 7 (page_7_chunk_0)`, `Page 7 (page_7_chunk_1)` |
| **Q2** | Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period? | Within **7 days** of recovery (counted from the last day of illness or treatment). Requests submitted after the 7-day window will **not be accepted under any circumstances**, and the absence is treated as a regular unauthorized absence counting against attendance with zero relaxation. *(Page 24)* | All supporting documents for Medical Leave must be submitted within 7 days of recovery (counted from the last day of illness or treatment). If submitted after the 7-day window, the request will not be accepted under any circumstances, and the absence will be treated as a regular unauthorized absence counting against the student's attendance percentage with zero relaxation granted. | `Page 24 (page_24_chunk_0)` |
| **Q3** | What is the monthly subscription fee for using the campus swimming pool and indoor squash court? | `[not found]` *(Not present in the handbook)* | `[not found]` | None |
| **Q4** | What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first? | At least **40%** of total batch students; the **designated Faculty Coordinator** reviews the proposal first for initial review and feasibility approval before forwarding to Management. *(Page 38)* | A minimum support of 40% of the total batch students is required to propose a new student club. The proposal and budget must first be submitted to the designated Faculty Coordinator for initial review and feasibility approval. | `Page 38 (page_38_chunk_0)` |
| **Q5** | What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network? | `[not found]` *(Not present in the handbook)* | `[not found]` | None |

---

## Project Execution Output

![Project Execution Output](assets/execution_output.png)

<details>
<summary>Raw CLI Output</summary>

```text
=== Project 1: University Academic & Hostel Policy Advisor ===

Q1: I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?
Answer:  You will receive 4 marks in the attendance evaluation tier. However, because 72% is below the mandatory 75% eligibility threshold, you are strictly debarred (not eligible) from appearing in the Final Exam for that subject unless condoned via an approved medical exemption buffer (up to 15%).
Sources: Page 7 (page_7_chunk_0), Page 7 (page_7_chunk_1)
----------------------------------------------------------------------
Q2: Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?
Answer:  All supporting documents for Medical Leave must be submitted within 7 days of recovery (counted from the last day of illness or treatment). If submitted after the 7-day window, the request will not be accepted under any circumstances, and the absence will be treated as a regular unauthorized absence counting against the student's attendance percentage with zero relaxation granted.
Sources: Page 24 (page_24_chunk_0)
----------------------------------------------------------------------
Q3: What is the monthly subscription fee for using the campus swimming pool and indoor squash court?
Answer:  [not found]
Sources: None
----------------------------------------------------------------------
Q4: What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?
Answer:  A minimum support of 40% of the total batch students is required to propose a new student club. The proposal and budget must first be submitted to the designated Faculty Coordinator for initial review and feasibility approval.
Sources: Page 38 (page_38_chunk_0)
----------------------------------------------------------------------
Q5: What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?
Answer:  [not found]
Sources: None
----------------------------------------------------------------------
```

</details>
