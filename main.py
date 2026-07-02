"""
RETRIEVAL + GENERATION -- stage 2 of the RAG pipeline (the query side).

Run the server (after `python ingest.py` has built the index):

    uvicorn main:app --reload

Two endpoints, deliberately split along the RAG seam:

  GET  /search?q=...   RETRIEVAL ONLY. Embeds the query, finds the most
                       similar chunks, returns them with similarity
                       scores. No Claude call. This is your debugging
                       window: if the right chunks don't show up here,
                       no amount of prompting will fix the answer.

  POST /query          THE FULL PIPELINE. Same retrieval, then the
                       chunks are packed into a prompt and sent to
                       Claude, which writes an answer grounded in them.
                       Returns the answer plus which chunks were used.
"""

import anthropic
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "fahim_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CLAUDE_MODEL = "claude-opus-4-8"
TOP_K = 5  # how many chunks to retrieve per question

# ---- Startup: load everything once, reuse across requests --------------
# The embedding model here MUST be the same one used in ingest.py --
# vectors from different models live in different spaces and comparing
# them is meaningless.
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    collection = chroma_client.get_collection(COLLECTION_NAME)
except Exception as exc:
    raise RuntimeError(
        "No index found -- run `python ingest.py` first to build it."
    ) from exc

# Reads ANTHROPIC_API_KEY from the environment.
claude = anthropic.Anthropic()

app = FastAPI(title="fahim-rag")


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Embed the question and return the k most similar chunks.

    This is the heart of the R in RAG, and it's shared by both
    endpoints so /search shows you *exactly* what /query feeds Claude.
    """
    # Embed the question with the SAME model used at ingestion time.
    q_vector = embedding_model.encode([question])[0]

    results = collection.query(
        query_embeddings=[q_vector.tolist()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns lists-of-lists (one inner list per query; we sent
    # one query, so we read index [0] everywhere).
    hits = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "source": meta["source"],
            "chunk_index": meta["chunk_index"],
            # Chroma reports cosine *distance* (0 = identical direction,
            # 2 = opposite). Flip it to similarity so higher = better,
            # which is what most people expect when eyeballing scores.
            "similarity": round(1 - dist, 4),
            "text": text,
        })
    return hits


# ---- GET /search: retrieval only, no generation -------------------------

@app.get("/search")
def search(q: str, k: int = TOP_K):
    """Inspect raw retrieval quality, separate from answer quality."""
    return {"query": q, "results": retrieve(q, k)}


# ---- POST /query: retrieval + generation --------------------------------

class QueryRequest(BaseModel):
    question: str


SYSTEM_PROMPT = (
    "You are a question-answering assistant. Answer using ONLY the "
    "provided context chunks. If the context does not contain the "
    "answer, say so plainly -- do not fall back on general knowledge. "
    "Cite the source filename(s) you drew from."
)


@app.post("/query")
def query(req: QueryRequest):
    """Full RAG: retrieve chunks, build a prompt around them, ask Claude."""
    hits = retrieve(req.question)

    # Build the context block. Each chunk is labeled with its source so
    # Claude can cite it, and so hallucinated citations are easy to spot.
    context = "\n\n".join(
        f"--- Chunk [{i + 1}] (source: {h['source']}, chunk {h['chunk_index']}) ---\n"
        f"{h['text']}"
        for i, h in enumerate(hits)
    )
    user_prompt = (
        f"Context chunks retrieved from the document store:\n\n{context}\n\n"
        f"Question: {req.question}"
    )

    try:
        response = claude.messages.create(
            model=CLAUDE_MODEL,
            # Grounded answers are short; 1024 tokens is plenty. If you
            # ever see stop_reason == "max_tokens", raise this.
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
    except (TypeError, anthropic.AuthenticationError) as exc:
        # TypeError = no credentials configured at all (the SDK raises it at
        # request time); AuthenticationError = a key was set but rejected.
        raise HTTPException(
            status_code=500,
            detail="Anthropic auth failed -- set the ANTHROPIC_API_KEY "
                   "environment variable and restart the server.",
        ) from exc

    # response.content is a list of typed blocks; pull out the text ones.
    answer = "".join(b.text for b in response.content if b.type == "text")

    return {
        "answer": answer,
        # Echo back what was retrieved (minus the full text -- use
        # /search if you want to read the chunks). This is how you
        # verify the answer actually came from the right document.
        "used_chunks": [
            {k: h[k] for k in ("source", "chunk_index", "similarity")}
            for h in hits
        ],
    }
