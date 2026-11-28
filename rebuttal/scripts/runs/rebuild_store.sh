#!/bin/bash
# Retrieval store for the rebuttal runs (eZGk W3, oe9W W3): a copy of the paper's database (data_dump/aobdb.dump)
# whose trajectory summaries are cut to the 39 store-building scenarios (entrypoint_spin.sh, line 73) and re-embedded
# with a local model (benchmark/cods_track1/overrides/reembed_store.py, granite-embedding-30m-english).
# The paper's database is never modified. Result: rebuttal/pgdata_rebuttal, mounted by docker-compose.rebuttal.yml.
set -e
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
PG=$REPO/rebuttal/pgdata_rebuttal
HF=$REPO/rebuttal/hf_cache
mkdir -p "$PG" "$HF"
docker rm -f rb-pg >/dev/null 2>&1 || true
docker run -d --name rb-pg -e POSTGRES_USER=aob -e POSTGRES_PASSWORD=aobpass -e POSTGRES_DB=aobdb -p 15440:5432 \
  -v "$PG:/var/lib/postgresql/data" -v "$REPO/data_dump:/dump:ro" a2-pg17 >/dev/null
for i in $(seq 1 60); do docker exec rb-pg pg_isready -U aob -d aobdb -h localhost >/dev/null 2>&1 && break; sleep 1; done; sleep 3
docker exec rb-pg pg_restore -U aob -d aobdb --no-owner /dump/aobdb.dump

IDS="3,4,5,41,42,43,109,110,111,112,113,114,120,219,220,221,222,223,400,401,402,414,415,416,426,427,428,434,435,511,512,513,514,515,612,613,614,615,622"
docker exec rb-pg psql -U aob -d aobdb -Atc "
begin;
create table if not exists rebuttal_store_note(note text, at timestamptz default now());
delete from traj_task_summaries s using traj_docs d where s.doc_id=d.doc_id and d.json_id not in ($IDS);
insert into rebuttal_store_note(note) values ('kept only store-building scenarios: $IDS');
commit;"

docker run --rm --platform linux/amd64 -v "$REPO/benchmark/cods_track1/overrides:/ov:ro" -v "$HF:/root/.cache/huggingface" \
  -e DATABASE_URL=postgresql://aob:aobpass@host.docker.internal:15440/aobdb --entrypoint bash quay.io/assetopsbench/assetopsbench-extra \
  -lc 'source /opt/conda/etc/profile.d/conda.sh && conda activate assetopsbench && (python -c "import psycopg" 2>/dev/null || pip install -q "psycopg[binary]>=3.1"); python /ov/reembed_store.py'
docker exec rb-pg psql -U aob -d aobdb -Atc "select note from rebuttal_store_note order by at; select count(*), count(summary_vec) from traj_task_summaries;"
docker stop rb-pg >/dev/null
