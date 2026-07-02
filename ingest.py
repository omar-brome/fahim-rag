"""
INGESTION -- stage 1 of the RAG pipeline.

Turns raw documents into a searchable vector index. Run it whenever you
add, remove, or edit files in ./documents:

    python ingest.py

The four steps, in order:

  1. LOAD   read every .md and .txt file in ./documents
  2. CHUNK  split each document into overlapping ~500-token windows
  3. EMBED  turn each chunk into a 384-dimension vector using the
            all-MiniLM-L6-v2 model (runs locally, no API key)
  4. STORE  write chunks + vectors + metadata into a local ChromaDB
            collection on disk (./chroma_db)

Nothing here talks to Claude. Ingestion is purely about building the
index that retrieval (main.py) will search later.
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

DOCUMENTS_DIR = Path("documents")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "fahim_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking targets, expressed in *tokens*. We don't run a real tokenizer --
# for English text a reliable rule of thumb is 1 token ~= 0.75 words, so we
# convert the token targets into word counts and slide a window over words.
# That approximation is plenty accurate for chunking; exact token counts
# only matter when you're paying per token or hitting a hard model limit.
CHUNK_TOKENS = 500
OVERLAP_TOKENS = 50
WORDS_PER_TOKEN = 0.75
CHUNK_WORDS = int(CHUNK_TOKENS * WORDS_PER_TOKEN)      # ~375 words per chunk
OVERLAP_WORDS = int(OVERLAP_TOKENS * WORDS_PER_TOKEN)  # ~37 words of overlap


def chunk_text(text: str, chunk_words: int = CHUNK_WORDS,
               overlap_words: int = OVERLAP_WORDS) -> list[str]:
    """Split text into overlapping chunks with a sliding window over words.

    The window is `chunk_words` wide and advances by `chunk_words -
    overlap_words` each step, so the last `overlap_words` words of one
    chunk are repeated at the start of the next. That overlap is the
    insurance policy against a sentence (or a fact) being cut in half
    exactly at a chunk boundary -- whatever straddles the boundary
    appears whole in at least one of the two chunks.

    This is the simplest chunking strategy that works. The next step up
    (not done here, on purpose) is splitting on paragraph/heading
    boundaries so chunks align with the document's own structure.
    """
    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words  # how far the window advances each time
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + chunk_words]
        chunks.append(" ".join(window))
        # If this window already reached the end of the document, stop.
        # Without this check the overlap would produce a tiny duplicate
        # "tail" chunk containing only the last few words.
        if start + chunk_words >= len(words):
            break
    return chunks


def main() -> None:
    # ---- 1. LOAD ------------------------------------------------------
    files = sorted([*DOCUMENTS_DIR.glob("*.md"), *DOCUMENTS_DIR.glob("*.txt")])
    if not files:
        print(f"No .md or .txt files found in ./{DOCUMENTS_DIR} -- add some and re-run.")
        return

    # ---- 2. CHUNK -----------------------------------------------------
    # Collect everything into flat lists because ChromaDB's add() takes
    # parallel lists: ids[i], documents[i], embeddings[i], metadatas[i]
    # all describe the same chunk.
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for f in files:
        text = f.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            ids.append(f"{f.name}::chunk{i}")  # stable, human-readable ID
            documents.append(chunk)
            # Metadata travels with the chunk into the index, so retrieval
            # can tell you *where* a hit came from -- that's what makes
            # the answers verifiable.
            metadatas.append({"source": f.name, "chunk_index": i})
        print(f"  {f.name}: {len(chunks)} chunk(s)")

    # ---- 3. EMBED -----------------------------------------------------
    # The model maps each chunk to a 384-dim vector where semantically
    # similar text ends up geometrically close. First run downloads the
    # model (~90 MB) to the local cache; after that it's offline.
    print(f"\nLoading embedding model '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(documents, show_progress_bar=True)

    # ---- 4. STORE -----------------------------------------------------
    # Recreate the collection from scratch on every run. Simplest way to
    # keep the index in sync with ./documents -- no stale chunks from
    # files you've since deleted or edited.
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # first run: nothing to delete
    collection = client.create_collection(
        name=COLLECTION_NAME,
        # Tell Chroma to rank results by cosine similarity (angle between
        # vectors) rather than the default L2 (straight-line) distance.
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    # ---- SUMMARY ------------------------------------------------------
    print("\nIngestion complete:")
    print(f"  files processed:     {len(files)}")
    print(f"  chunks created:      {len(documents)}")
    print(f"  embedding dimension: {embeddings.shape[1]}")
    print(f"  index stored in:     ./{CHROMA_DIR} (collection '{COLLECTION_NAME}')")


if __name__ == "__main__":
    main()
