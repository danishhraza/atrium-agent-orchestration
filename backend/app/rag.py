"""Knowledge boxes: per-user document stores with per-agent access control ("selective RAG").

The access check lives HERE, in the retrieval query, not in the prompt. An agent that is not
assigned a box cannot retrieve from it no matter what it (or a prompt injection) asks for.

Search has two paths:
  pgvector  (Postgres with the extension, migration 0005) - each chunk's vector is also stored in an
            indexed vector(1536) column, and Postgres returns the nearest chunks itself.
  portable  (SQLite, or Postgres without pgvector) - the vectors are stored as bytes and compared in
            NumPy. Exact, and fine for thousands of chunks, but it reads every chunk of the boxes.
Chunks with no indexed vector (a different embedding size) are always searched the portable way, so
the two paths can run side by side.
"""
import hashlib
import io
import os
import re
from functools import lru_cache

import numpy as np
from sqlalchemy import text
from sqlmodel import select

from . import llm, storage, telemetry
from .config import settings
from .db import AgentBox, Box, Chunk, Document, engine, session

VECTOR_DIM = 1536  # the indexed column's size (OpenAI text-embedding-3-small); see migration 0005
LOCAL_DIM = VECTOR_DIM  # the offline embedder matches it, so its vectors are indexed too


@lru_cache(maxsize=1)
def pgvector() -> bool:
    """True when the database has the indexed vector column (Postgres + pgvector, migration 0005)."""
    if not settings.db_url.startswith("postgresql"):
        return False
    with engine.connect() as c:
        return bool(c.execute(text("SELECT 1 FROM information_schema.columns "
                                   "WHERE table_name = 'chunk' AND column_name = 'embedding_vec'")).first())


def _literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


def extract_text(filename: str, data: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunks of roughly `size` characters with a little overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # a single huge paragraph: hard-split it
            head, p = p[:size], p[size - overlap:]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if cur and len(cur) + len(p) + 2 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def _local_embed(text: str) -> np.ndarray:
    """The "local" embedding option: feature-hashed words + bigrams. Lexical, not semantic, but needs no key."""
    vec = np.zeros(LOCAL_DIM, dtype=np.float32)
    toks = re.findall(r"[a-z0-9]+", text.lower())
    for feat in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
        h = int.from_bytes(hashlib.md5(feat.encode()).digest()[:8], "little")
        vec[h % LOCAL_DIM] += 1.0 if (h >> 63) else -1.0
    return vec


async def embed(key: str, texts: list[str]) -> np.ndarray:
    if settings.embedding_model == "local":
        mat = np.stack([_local_embed(t) for t in texts])
    else:
        mat = np.array(await llm.embed(key, texts), dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms == 0, 1, norms)


async def ingest(key: str, user_id: str, box_id: str, filename: str, data: bytes) -> Document:
    chunks = chunk_text(extract_text(filename, data))
    if not chunks:
        raise ValueError("No text could be extracted from this file.")
    vectors = await embed(key, chunks)
    safe = os.path.basename(filename)
    await storage.save(user_id, box_id, safe, data)  # the original, so the box can be re-indexed later

    with session() as s:
        doc = Document(user_id=user_id, box_id=box_id, filename=safe, n_chunks=len(chunks))
        s.add(doc)
        rows = [Chunk(box_id=box_id, document_id=doc.id, text=t, embedding=v.tobytes()) for t, v in zip(chunks, vectors)]
        s.add_all(rows)
        s.flush()
        if pgvector() and vectors.shape[1] == VECTOR_DIM:
            s.execute(text("UPDATE chunk SET embedding_vec = CAST(:v AS vector) WHERE id = :id"),
                      [{"v": _literal(v), "id": r.id} for r, v in zip(rows, vectors)])
        s.commit()
        return doc


def allowed_boxes(agent_id: str) -> list[Box]:
    with session() as s:
        ids = s.exec(select(AgentBox.box_id).where(AgentBox.agent_id == agent_id)).all()
        return list(s.exec(select(Box).where(Box.id.in_(ids))).all()) if ids else []


async def search(key: str, agent_id: str, query: str, k: int = 5) -> list[dict]:
    """Top-k chunks across the boxes this agent is assigned. Unassigned boxes are never read."""
    boxes = {b.id: b.name for b in allowed_boxes(agent_id)}
    with telemetry.observation("knowledge-search", as_type="retriever",
                               input={"query": query, "boxes": sorted(boxes.values())}) as obs:
        if not boxes:
            obs.update(output=[])
            return []
        q = (await embed(key, [query]))[0]
        ids = list(boxes)
        hits: list[tuple[float, str, str, str]] = []  # (score, text, box_id, document_id)
        with session() as s:
            docs = {d.id: d.filename for d in s.exec(select(Document).where(Document.box_id.in_(ids))).all()}
            portable = select(Chunk).where(Chunk.box_id.in_(ids))
            if pgvector() and q.shape == (VECTOR_DIM,):
                # Postgres ranks by cosine distance over the indexed column and returns only the top k.
                rows = s.execute(text(
                    "SELECT text, box_id, document_id, 1 - (embedding_vec <=> CAST(:q AS vector)) AS score "
                    "FROM chunk WHERE box_id = ANY(:boxes) AND embedding_vec IS NOT NULL "
                    "ORDER BY embedding_vec <=> CAST(:q AS vector) LIMIT :k"), {"q": _literal(q), "boxes": ids, "k": k}).all()
                hits += [(float(r.score), r.text, r.box_id, r.document_id) for r in rows]
                portable = portable.where(text("embedding_vec IS NULL"))
            for c in s.exec(portable).all():
                vec = np.frombuffer(c.embedding, dtype=np.float32)
                if vec.shape == q.shape:  # skip chunks embedded with a different model
                    hits.append((float(vec @ q), c.text, c.box_id, c.document_id))
        hits.sort(key=lambda h: h[0], reverse=True)
        out = [{"score": round(sc, 3), "box": boxes[b], "document": docs.get(d, "?"), "text": t}
               for sc, t, b, d in hits[:k]]
        obs.update(output=[{k_: v for k_, v in h.items() if k_ != "text"} for h in out])
        return out
