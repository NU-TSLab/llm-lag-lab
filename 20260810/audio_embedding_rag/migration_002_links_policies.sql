BEGIN;
CREATE TABLE IF NOT EXISTS audio_embedding_rag.response_hierarchy_links (
    response_id bigint NOT NULL REFERENCES audio_embedding_rag.responses(response_id) ON DELETE CASCADE,
    node_id bigint NOT NULL REFERENCES public.hierarchy_nodes(node_id) ON DELETE CASCADE,
    rank smallint NOT NULL CHECK (rank > 0),
    similarity double precision NOT NULL,
    link_method text NOT NULL,
    PRIMARY KEY (response_id, node_id, link_method)
);
CREATE TABLE IF NOT EXISTS audio_embedding_rag.retrieval_policies (
    policy_name text PRIMARY KEY,
    configuration jsonb NOT NULL,
    evaluation jsonb NOT NULL,
    adopted boolean NOT NULL DEFAULT false,
    rationale text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS response_hierarchy_links_node_idx
    ON audio_embedding_rag.response_hierarchy_links(node_id);
COMMIT;
