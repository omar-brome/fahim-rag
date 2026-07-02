# fahim-rag (فهيم)

*Fahim* is Arabic for "the knowledgeable one" — a fitting name for a program whose
whole job is to read your documents and answer questions about them.

This is a **minimal, learning-first RAG pipeline** built with Python, FastAPI,
ChromaDB, and the Claude API. No LangChain, no framework magic: every stage of
the pipeline is a small, heavily commented piece of code you can read top to
bottom. If you want to *understand* RAG rather than just run a demo, this repo
is for you.

---

## What is RAG?

Large language models have two hard limitations:

1. **They don't know your data.** Your team's wiki, your project notes, your
   contracts — none of it was in the training data.
2. **Their knowledge is frozen.** Anything written after the model's training
   cutoff simply doesn't exist to it. Asked anyway, models sometimes
   *hallucinate* — produce confident, plausible, wrong answers.

**Retrieval-Augmented Generation (RAG)** fixes both without touching the model
itself. Instead of hoping the model knows the answer, you *hand it the answer's
raw material* at question time:

1. **Ingest (once):** split your documents into chunks, convert each chunk into
   an *embedding* — a vector of numbers where similar meanings land close
   together — and store them in a vector database.
2. **Retrieve (per question):** embed the incoming question the same way and
   find the chunks whose vectors sit closest to it. Those are the passages most
   likely to contain the answer.
3. **Generate:** paste the retrieved chunks into the prompt and ask the LLM to
   answer *using only that context*, citing where each fact came from.

The model stops being an oracle and becomes a very good reader.

## Why RAG? Advantages and benefits

- **Your data, without retraining.** Teaching a model new knowledge by
  fine-tuning is slow, expensive, and needs repeating every time the data
  changes. With RAG, updating knowledge = re-running ingestion on the changed
  files. Minutes, not GPU-weeks.
- **Verifiable answers.** Because the answer is grounded in retrieved chunks,
  the system can cite its sources — and you can check them. This repo returns
  the exact chunks used for every answer, precisely so you can audit it.
- **Dramatically fewer hallucinations.** A model told "answer only from this
  context, say so if it's not there" fabricates far less than one answering
  from memory.
- **Always current.** The index is as fresh as your last ingestion run. New
  document today, correct answers today.
- **Data stays under your control.** Documents live in your vector store; only
  the handful of relevant chunks per question are sent to the LLM. That's a
  much smaller and more controllable exposure than uploading a whole corpus —
  and access rules can be enforced at retrieval time.
- **Cost-efficient at scale.** The knowledge lives in cheap storage, not in
  expensive model weights. One index can serve any model, and swapping to a
  better LLM later requires zero re-processing of your documents.

## Where RAG is used in the real world

- **Customer support** — chatbots that answer from the actual help center,
  product manuals, and past tickets, with links to the source article.
- **Enterprise knowledge search** — "ask the wiki" assistants over Confluence,
  Notion, SharePoint, Google Drive, and decades of internal PDFs.
- **Legal, medical, and financial analysis** — question-answering over
  contracts, case law, clinical guidelines, and filings, where citing the
  exact source passage isn't nice-to-have, it's mandatory.
- **Coding assistants** — answering questions grounded in a specific codebase,
  its internal docs, and its API references rather than generic knowledge.
- **E-commerce and product Q&A** — "will this fit my model X?" answered from
  spec sheets and reviews.
- **Education and research** — study assistants over textbooks and paper
  collections that quote and cite rather than improvise.

---

## How this pipeline works

```
 INGESTION (ingest.py — run once, and after document changes)
 ┌───────────────┐    ┌─────────┐    ┌──────────────┐    ┌────────────┐
 │ ./documents   │ →  │  chunk  │ →  │    embed     │ →  │  ChromaDB  │
 │ (.md, .txt)   │    │ ~500 tok│    │ MiniLM-L6-v2 │    │ ./chroma_db│
 └───────────────┘    │ overlap │    │  (local)     │    └────────────┘
                      └─────────┘    └──────────────┘

 QUERY TIME (main.py — the FastAPI server)
 ┌──────────┐   ┌───────┐   ┌────────────────┐   ┌────────────────────┐
 │ question │ → │ embed │ → │ top-5 chunks   │ → │ Claude writes the  │
 └──────────┘   └───────┘   │ from ChromaDB  │   │ answer, grounded   │
                            └───────┬────────┘   │ in those chunks    │
                                    │            └────────────────────┘
                        GET /search stops here.
                        POST /query does the whole row.
```

| File                  | Role |
|-----------------------|------|
| `ingest.py`           | Load → chunk → embed → store. The chunking is hand-rolled (sliding window, ~500 tokens with ~50 overlap) so you can see exactly how it works. |
| `main.py`             | The FastAPI server. `GET /search` = retrieval only (debugging window). `POST /query` = retrieval + Claude generation. |
| `eval.py`             | Runs `eval_questions.json` through the server and prints a pass/fail table: did the expected document make it into the retrieved top-5? |
| `eval_questions.json` | Test questions, each paired with the document its answer lives in. |
| `documents/`          | Your knowledge base. Ships with three fictional sample docs — replace them with your own. |
| `SETUP.md`            | Deeper explanations: what chunk overlap is for, the /search-vs-/query split, and what breaks at scale. |

---

## Getting started

### Prerequisites

- **Python 3.10+** (developed on 3.14)
- An **Anthropic API key** — create one at [platform.claude.com](https://platform.claude.com)
  (only needed for `/query`; ingestion, `/search`, and the retrieval eval run
  fully offline)
- ~2 GB of disk for dependencies (PyTorch is the big one) and a few minutes for
  the first install

### 1. Install

```powershell
git clone https://github.com/<you>/fahim-rag.git
cd fahim-rag
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # macOS/Linux
```

### 2. Build the index

```powershell
.\.venv\Scripts\python ingest.py
```

You should see a summary: files processed, chunks created, embedding dimension
(384). The first run downloads the ~90 MB embedding model; afterwards it's
offline. Re-run this any time you change the `documents/` folder.

### 3. Set your API key and start the server

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."        # PowerShell
# export ANTHROPIC_API_KEY="sk-ant-..."      # macOS/Linux

.\.venv\Scripts\uvicorn main:app --reload
```

### 4. Ask it something

Check retrieval first (no API key needed):

```bash
curl "http://localhost:8000/search?q=what+is+the+house+rule+for+flanking"
```

Then the full pipeline:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Vizier Malik hiding?"}'
```

The response contains the `answer` plus `used_chunks` — the source file,
chunk index, and similarity score of everything Claude was shown. That's your
audit trail.

### 5. Measure it

```powershell
.\.venv\Scripts\python eval.py --search-only   # retrieval quality, no API key
.\.venv\Scripts\python eval.py                 # full pipeline through Claude
```

### 6. Make it yours

Drop your own `.md`/`.txt` files into `documents/`, delete the `sample_*`
files, re-run `python ingest.py`, and rewrite `eval_questions.json` with
questions about *your* documents. Details and caveats in
[SETUP.md](SETUP.md).

---

## The one debugging habit to build

When a RAG answer is wrong there are only two suspects: **retrieval fetched
the wrong chunks**, or **generation misused the right ones**. This repo splits
them into separate endpoints on purpose — check `GET /search` first, every
time. If the right chunk isn't in the top 5 there, no prompt engineering will
save the answer; the problem is chunking, embedding, or the query. If the
right chunk *is* there, the problem is the prompt or the model. This one habit
is most of RAG debugging.

## Tech stack

| Piece            | Choice                              | Why |
|------------------|-------------------------------------|-----|
| Web framework    | FastAPI + uvicorn                   | Small, typed, self-documenting (`/docs` gives you a free UI) |
| Vector store     | ChromaDB (embedded, on-disk)        | Zero servers to run; one folder on disk |
| Embeddings       | sentence-transformers, all-MiniLM-L6-v2 | Free, local, no API key, 384-dim, plenty good for learning |
| Generation       | Claude (claude-opus-4-8)            | The G in RAG |
| Chunking         | ~70 lines of hand-written Python    | The point is to understand it |
