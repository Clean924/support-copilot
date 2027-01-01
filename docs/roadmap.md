# Roadmap

## Week 1 — Classifier + API skeleton
- [x] Repository scaffold
- [x] Download Bitext data, deduplicate, stratified split
- [x] TF-IDF + Logistic Regression baseline with recorded metrics
- [x] Embedding-based classifier comparison
- [x] FastAPI `POST /tickets/classify` with routing rules
- [ ] MLflow experiment tracking

## Week 2 — RAG + database + demo
- [x] Write help-centre knowledge-base documents (12 EchoThreads policies; growing)
- [x] Chunking + multilingual embeddings + cosine retrieval (pgvector pending)
- [x] Cited reply drafting behind a drafter interface (template fallback, mocked in tests)
- [x] Optional OpenAI-compatible LLM drafter (`LLM_API_KEY`/`LLM_BASE_URL`/`LLM_MODEL`), grounded prompt with citations, mock-tested
- [x] Persistence for tickets, predictions, drafts, feedback (SQLite via stdlib; `GET /tickets`, `POST /tickets/{id}/feedback`) — PostgreSQL/pgvector remains a future upgrade
- [ ] Streamlit demo frontend

## Week 3 — Evaluation + shipping
- [ ] 60-question RAG golden set: Hit@k, MRR, refusal accuracy (10-question v1 done)
- [x] One controlled comparison: hybrid (BM25 + vector, RRF) vs vector-only vs keyword-only retrieval on the golden set
- [x] pytest + GitHub Actions CI
- [x] Docker Compose one-command startup
- [x] README with architecture, results table, limitations
