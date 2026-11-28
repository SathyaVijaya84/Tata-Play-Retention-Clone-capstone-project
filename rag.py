"""rag.py -- shared retrieval code: chunking, the Chroma vector store, retrieve() and the grounded answer().

Used by part_d_rag.py (evaluation) and copilot.py (retention briefs).

Embedding model: all-MiniLM-L6-v2 (free, open source, downloads once and is cached).
  EMBEDDING=onnx (default) -> chromadb's built-in ONNXMiniLM_L6_V2, no PyTorch needed (~80 MB download)
  EMBEDDING=st             -> SentenceTransformerEmbeddingFunction (needs sentence-transformers + PyTorch 2.6+)
Both give the same similarities to within 0.001.
"""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer subscriber questions about company policy. Answer using only the "
                   "context below. If the context does not contain the answer, say you do not have enough "
                   "information to answer that. Do not use outside knowledge.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def embedding_function():
    """Return the embedding function chosen by the EMBEDDING environment variable (default: onnx)."""
    if os.environ.get("EMBEDDING", "onnx").lower() == "st":
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return embedding_functions.ONNXMiniLM_L6_V2()


def embedding_name():
    """Human-readable name of the embedding function in use (printed in the logs and the README)."""
    return ("SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
            if os.environ.get("EMBEDDING", "onnx").lower() == "st" else "ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2)")


def chunk_text(text, size=400, overlap=60):
    """Split text into fixed-size character chunks that overlap.

    Chunks start at 0, size-overlap, 2*(size-overlap), ... and each is text[start:start+size].
    A start is used only while start + overlap < len(text), so no chunk is made only of text the previous
    chunk already covered.
    """
    step, chunks, start = size - overlap, [], 0
    while start == 0 or start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policies():
    """Return {file name: text} for the five policy files."""
    out = {}
    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            out[os.path.basename(path)] = f.read()
    return out


def build_collection(size=400, overlap=60, name=None):
    """Chunk every policy file and store the chunks in an in-memory Chroma collection with cosine distance."""
    client = chromadb.Client()
    name = name or f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, embedding_function=embedding_function(),
                                   metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}::{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(col, query, k=3):
    """Return the k most similar chunks as dicts {source, similarity, text}; similarity = 1 - cosine distance."""
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def format_context(hits):
    """Each chunk preceded by [<file name>] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(col, question, threshold, grounded=True):
    """Answer a policy question.

    grounded=True : refuse (without calling the model) when the best similarity is below `threshold`;
                    otherwise send the top-3 chunks as context with an 'only the context' instruction.
    grounded=False: the weak baseline -- no threshold, no context, no grounding instruction.
    Returns (answer_text, list_of_sources).
    """
    hits = retrieve(col, question, k=3)
    if not grounded:
        return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM},
                         {"role": "user", "content": question}]), []
    if hits[0]["similarity"] < threshold:
        return FALLBACK, []
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    reply = call_llm([{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}])
    return reply, [h["source"] for h in hits]
