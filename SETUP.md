# fahim-rag — Setup & Concepts

A minimal RAG (Retrieval-Augmented Generation) pipeline: local documents →
chunks → embeddings → ChromaDB → retrieval → Claude. Four files, no
frameworks, every stage visible.

## Quick start

```powershell
# 1. Create the environment and install dependencies
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 2. Build the index from ./documents (re-run whenever documents change)
.\.venv\Scripts\python ingest.py

# 3. Set your API key (only needed for /query, the generation step)
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# 4. Start the server
.\.venv\Scripts\uvicorn main:app --reload

# 5. In another terminal: check retrieval, then the full pipeline
curl "http://localhost:8000/search?q=what+is+the+max+line+length"
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"question": "What is the max line length?"}'

# 6. Run the eval
.\.venv\Scripts\python eval.py --search-only   # retrieval only, no API key needed
.\.venv\Scripts\python eval.py                 # full pipeline through Claude
```

## Adding your own documents

1. Drop `.md` or `.txt` files into `./documents` (and delete the three
   `sample_*` files once you don't need them).
2. Re-run `python ingest.py`. It rebuilds the index **from scratch** each
   time — chunks from deleted or edited files never linger.
3. Update `eval_questions.json` with 5–10 questions about *your* documents,
   each with the filename the answer lives in. The eval is only meaningful
   when it targets the documents actually in the index.
4. Re-run `python eval.py --search-only` to see whether retrieval finds the
   right documents for your questions.

> **Eval caveat:** the pass check is "expected document appears in the top 5
> retrieved chunks". If your whole index holds 5 or fewer chunks (like the
> tiny sample set), every chunk is always retrieved and everything passes
> trivially. The eval becomes a real signal once you have meaningfully more
> chunks than `TOP_K` — which your real documents will provide. Until then,
> the `TOP HIT` column (is the right doc ranked #1?) is the honest metric.

## What chunk overlap is for

Documents get split into ~500-token chunks because embedding a whole
document into one vector blurs it into mush — a vector that's "sort of
about everything" matches nothing well. Small chunks keep each vector
sharply about one thing.

But splitting has a failure mode: the split point is arbitrary, so it will
sometimes land *in the middle of the one sentence that answers your
question*. Half the sentence ends up in chunk 6, half in chunk 7, and
neither half embeds to anything close to the question — the fact
effectively vanishes from the index.

Overlap is the insurance against that. Each chunk repeats the last ~50
tokens of the previous one, so anything that straddles a boundary appears
**whole** in at least one chunk. The cost is mild duplication in the index;
the benefit is that no fact can be destroyed by an unlucky split point.

## /search vs /query — the split that matters

- **`GET /search?q=...`** does retrieval **only**: embed the question, find
  the nearest chunks, return them with similarity scores. No Claude, no
  API key, no generation.
- **`POST /query`** does the full pipeline: the same retrieval, then the
  chunks are packed into a prompt and Claude writes an answer grounded in
  them. It returns the answer *plus* the chunks it used.

Why this split is the #1 debugging tool: when a RAG answer is wrong, there
are exactly two suspects — **retrieval fetched the wrong chunks**, or
**generation misused the right ones**. `/search` isolates the first
suspect. If the correct chunk isn't in the `/search` top 5, the problem is
retrieval (chunking, embedding, or the query itself) and no prompt
engineering will save you. If the right chunk *is* there but the answer is
still wrong, the problem is the prompt or the model. Always check `/search`
first; it's free and it cuts the search space in half.

## What breaks at scale

This pipeline holds up fine into the thousands of chunks, but at real scale
(tens of thousands of documents, many users) three things give out. First,
rebuilding the whole index on every ingest becomes hours of embedding work —
the fix is incremental ingestion: hash each file, re-embed only what
changed. Second, pure vector search starts missing exact identifiers (error
codes, function names, part numbers) that keyword search catches trivially —
the fix is hybrid retrieval (BM25 keyword search + vector search, merged),
usually with a reranker model re-ordering the merged candidates before they
reach the LLM. Third, embedded ChromaDB is a single-process store on one
disk — the fix is a served vector database (Qdrant, Weaviate, pgvector,
or Chroma's own client-server mode) that handles concurrent writes and
replication. None of this changes the architecture you just built; every
production system is still load → chunk → embed → store → retrieve →
generate, just with sturdier parts.
