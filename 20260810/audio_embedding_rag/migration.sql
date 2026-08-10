BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS audio_embedding_rag;

CREATE TABLE IF NOT EXISTS audio_embedding_rag.responses (
    response_id bigserial PRIMARY KEY,
    participant_id text NOT NULL,
    question_no smallint NOT NULL CHECK (question_no BETWEEN 1 AND 6),
    audio_file text NOT NULL UNIQUE,
    true_label text NOT NULL CHECK (true_label IN ('低','中','高')),
    test_score double precision,
    transcript text,
    duration_seconds double precision NOT NULL CHECK (duration_seconds > 0),
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (participant_id, question_no)
);

CREATE TABLE IF NOT EXISTS audio_embedding_rag.embeddings (
    response_id bigint NOT NULL REFERENCES audio_embedding_rag.responses(response_id) ON DELETE CASCADE,
    model_name text NOT NULL,
    model_revision text NOT NULL,
    layer smallint NOT NULL CHECK (layer >= 0),
    pooling text NOT NULL CHECK (pooling IN ('mean','mean_std_projected')),
    dimensions integer NOT NULL CHECK (dimensions = 768),
    embedding vector(768) NOT NULL,
    l2_norm_before double precision NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (response_id, model_name, layer, pooling)
);

CREATE INDEX IF NOT EXISTS responses_participant_idx
    ON audio_embedding_rag.responses(participant_id);
CREATE INDEX IF NOT EXISTS responses_question_idx
    ON audio_embedding_rag.responses(question_no);
CREATE INDEX IF NOT EXISTS embeddings_model_layer_idx
    ON audio_embedding_rag.embeddings(model_name, layer, pooling);
CREATE INDEX IF NOT EXISTS embeddings_cosine_hnsw_idx
    ON audio_embedding_rag.embeddings USING hnsw (embedding vector_cosine_ops);

COMMENT ON SCHEMA audio_embedding_rag IS
    'WavLM/HuBERT answer embeddings. Separated from text hierarchy vectors to prevent incompatible vector spaces.';
COMMENT ON TABLE audio_embedding_rag.embeddings IS
    'L2-normalized utterance vectors; retrieval must exclude the query participant.';

COMMIT;
