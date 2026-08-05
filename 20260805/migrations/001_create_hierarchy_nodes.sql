BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS hierarchy_nodes (
    node_id bigserial PRIMARY KEY,
    metadata_id integer NOT NULL REFERENCES metadata(id) ON DELETE CASCADE,
    parent_id bigint REFERENCES hierarchy_nodes(node_id) ON DELETE SET NULL,
    level smallint NOT NULL CHECK (level BETWEEN 0 AND 2),
    type text NOT NULL CHECK (length(type) > 0),
    content text NOT NULL CHECK (length(content) > 0),
    embedding vector(2048) NOT NULL,
    source_text text NOT NULL,
    source_location text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    source_document_id integer NOT NULL UNIQUE REFERENCES documents(id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS hierarchy_nodes_metadata_idx
    ON hierarchy_nodes(metadata_id);
CREATE INDEX IF NOT EXISTS hierarchy_nodes_parent_idx
    ON hierarchy_nodes(parent_id);
CREATE INDEX IF NOT EXISTS hierarchy_nodes_level_type_idx
    ON hierarchy_nodes(level, type);
-- pgvector vector HNSW supports at most 2000 dimensions; use exact cosine search for 2048 dimensions.

COMMIT;
