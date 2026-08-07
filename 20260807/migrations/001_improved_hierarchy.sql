BEGIN;
DROP TABLE IF EXISTS hierarchy_nodes CASCADE;
CREATE TABLE hierarchy_nodes (
    node_id bigserial PRIMARY KEY,
    metadata_id integer NOT NULL REFERENCES metadata(id) ON DELETE CASCADE,
    parent_id bigint REFERENCES hierarchy_nodes(node_id) ON DELETE SET NULL,
    level smallint NOT NULL CHECK (level BETWEEN 0 AND 2),
    node_kind text NOT NULL CHECK (node_kind IN ('paper_root','section_root','detail')),
    type text NOT NULL,
    classification_confidence double precision NOT NULL CHECK (classification_confidence BETWEEN 0 AND 1),
    content text NOT NULL CHECK (length(content)>0),
    embedding vector(2048) NOT NULL,
    source_text text NOT NULL,
    source_location text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    source_document_id integer NOT NULL UNIQUE REFERENCES documents(id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX hierarchy_nodes_metadata_idx ON hierarchy_nodes(metadata_id);
CREATE INDEX hierarchy_nodes_parent_idx ON hierarchy_nodes(parent_id);
CREATE INDEX hierarchy_nodes_level_type_idx ON hierarchy_nodes(level,type);
CREATE INDEX hierarchy_nodes_kind_idx ON hierarchy_nodes(node_kind);
COMMIT;
