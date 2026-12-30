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
- [ ] PostgreSQL persistence for tickets, predictions, drafts, feedback
- [ ] Streamlit demo frontend

## Week 3 — Evaluation + shipping
- [ ] 60-question RAG golden set: Hit@k, MRR, refusal accuracy (10-question v1 done)
- [ ] One controlled comparison (e.g. hybrid vs vector-only retrieval)
- [ ] pytest + GitHub Actions CI
- [ ] Docker Compose one-command startup
- [ ] README with architecture, results table, limitations
