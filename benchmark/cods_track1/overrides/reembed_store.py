"""Re-embed traj_task_summaries.summary_vec with the local embedder (rebuttal runs only).

Run against a COPY of the paper DB, never the original. Writes a note row to
rebuttal_store_note so the DB records which model produced the vectors.
"""

import os
import sys

import psycopg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local_embedder  # noqa: E402

db_url = os.environ["DATABASE_URL"]


def lit(v):
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


with psycopg.connect(db_url) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT summary_id, summary FROM traj_task_summaries ORDER BY summary_id")
        rows = cur.fetchall()
        for i, (sid, summary) in enumerate(rows, 1):
            cur.execute("UPDATE traj_task_summaries SET summary_vec = %s::vector WHERE summary_id = %s",
                        (lit(local_embedder.embed(summary or "")), sid))
            if i % 20 == 0:
                print(f"{i}/{len(rows)}", flush=True)
        cur.execute("CREATE TABLE IF NOT EXISTS rebuttal_store_note(note text, at timestamptz default now())")
        cur.execute("INSERT INTO rebuttal_store_note(note) VALUES (%s)",
                    (f"summary_vec re-embedded with {local_embedder.model_id()} (CLS, L2-normalized, zero-padded); {len(rows)} rows",))
    conn.commit()
print(f"done: {len(rows)} rows")
