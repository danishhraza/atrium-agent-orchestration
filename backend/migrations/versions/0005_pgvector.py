"""pgvector: indexed vector search on Postgres

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-29

Postgres only. Turns on the pgvector extension, adds chunk.embedding_vec (vector(1536)) with an HNSW
index for cosine distance, and copies every existing 1536-dimension embedding into it. Search then asks
Postgres for the nearest chunks instead of loading every chunk into Python.

The column is not on the SQLModel class (SQLite has no vector type); app/rag.py reads and writes it
with SQL, and migrations/env.py tells autogenerate to leave it alone.

If the extension cannot be turned on (no permission, or a Postgres without pgvector), this migration
skips the column and the app keeps searching the portable way. It never blocks startup.
"""
from typing import Sequence, Union

import numpy as np
import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: Union[str, Sequence[str], None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

DIM = 1536


def upgrade() -> None:
    conn = op.get_bind()
    if conn.dialect.name != "postgresql":
        return
    try:
        with conn.begin_nested():  # a savepoint: a refused extension must not abort the whole upgrade
            conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
    except sa.exc.DBAPIError as e:
        print(f"pgvector not available ({e.orig}); search stays in Python.")
        return
    conn.execute(sa.text(f"ALTER TABLE chunk ADD COLUMN IF NOT EXISTS embedding_vec vector({DIM})"))
    for chunk_id, raw in conn.execute(sa.text("SELECT id, embedding FROM chunk WHERE embedding_vec IS NULL")).all():
        vec = np.frombuffer(raw, dtype=np.float32)
        if vec.shape == (DIM,):
            conn.execute(sa.text("UPDATE chunk SET embedding_vec = CAST(:v AS vector) WHERE id = :id"),
                         {"v": "[" + ",".join(f"{x:.7g}" for x in vec) + "]", "id": chunk_id})
    conn.execute(sa.text("CREATE INDEX IF NOT EXISTS ix_chunk_embedding_vec ON chunk "
                         "USING hnsw (embedding_vec vector_cosine_ops)"))


def downgrade() -> None:
    conn = op.get_bind()
    if conn.dialect.name != "postgresql":
        return
    conn.execute(sa.text("DROP INDEX IF EXISTS ix_chunk_embedding_vec"))
    conn.execute(sa.text("ALTER TABLE chunk DROP COLUMN IF EXISTS embedding_vec"))
