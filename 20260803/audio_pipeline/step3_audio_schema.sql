-- Sidecar schema: existing public tables are not altered.
CREATE SCHEMA IF NOT EXISTS audio_integration;

CREATE TABLE IF NOT EXISTS audio_integration.audio_responses (
    response_id uuid PRIMARY KEY,
    participant_id text NOT NULL,
    question_no smallint NOT NULL CHECK (question_no BETWEEN 1 AND 6),
    question_topic text NOT NULL,
    audio_file text NOT NULL UNIQUE,
    transcript_sha256 char(64),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (participant_id, question_no)
);

CREATE TABLE IF NOT EXISTS audio_integration.audio_feature_sets (
    response_id uuid NOT NULL REFERENCES audio_integration.audio_responses(response_id) ON DELETE CASCADE,
    extractor_version text NOT NULL,
    asr_backend text NOT NULL,
    asr_model text NOT NULL,
    asr_cer double precision,
    timestamps_monotonic boolean NOT NULL,
    audio_duration_seconds double precision NOT NULL CHECK (audio_duration_seconds >= 0),
    response_start_latency_seconds double precision NOT NULL CHECK (response_start_latency_seconds >= 0),
    response_duration_seconds double precision NOT NULL CHECK (response_duration_seconds >= 0),
    word_count integer NOT NULL CHECK (word_count >= 0),
    filler_count integer NOT NULL CHECK (filler_count >= 0),
    filler_per_word double precision NOT NULL CHECK (filler_per_word >= 0),
    filler_per_second double precision NOT NULL CHECK (filler_per_second >= 0),
    silence_count_025s integer NOT NULL CHECK (silence_count_025s >= 0),
    silence_count_1s integer NOT NULL CHECK (silence_count_1s >= 0),
    pause_total_seconds_025s double precision NOT NULL CHECK (pause_total_seconds_025s >= 0),
    pause_mean_seconds_025s double precision NOT NULL CHECK (pause_mean_seconds_025s >= 0),
    silence_total_seconds double precision NOT NULL CHECK (silence_total_seconds >= 0),
    silence_rate double precision NOT NULL CHECK (silence_rate BETWEEN 0 AND 1),
    speech_seconds double precision NOT NULL CHECK (speech_seconds >= 0),
    speech_rate_words_per_second double precision NOT NULL CHECK (speech_rate_words_per_second >= 0),
    articulation_rate_words_per_second double precision NOT NULL CHECK (articulation_rate_words_per_second >= 0),
    repetition_count integer NOT NULL CHECK (repetition_count >= 0),
    repair_cue_count integer NOT NULL CHECK (repair_cue_count >= 0),
    self_repair_count integer NOT NULL CHECK (self_repair_count >= 0),
    quality_flags jsonb NOT NULL DEFAULT '[]'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (response_id, extractor_version)
);

-- Optional semantic association. No links are fabricated during step 3.
CREATE TABLE IF NOT EXISTS audio_integration.response_document_links (
    response_id uuid NOT NULL REFERENCES audio_integration.audio_responses(response_id) ON DELETE CASCADE,
    document_id integer NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    link_method text NOT NULL,
    relevance_score double precision,
    rank integer CHECK (rank > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (response_id, document_id, link_method)
);

CREATE INDEX IF NOT EXISTS audio_responses_participant_idx
    ON audio_integration.audio_responses(participant_id);
CREATE INDEX IF NOT EXISTS audio_responses_question_idx
    ON audio_integration.audio_responses(question_no);
CREATE INDEX IF NOT EXISTS response_document_links_document_idx
    ON audio_integration.response_document_links(document_id);

COMMENT ON SCHEMA audio_integration IS
    'Interpretable audio features; raw audio and timestamp annotations are not stored.';
COMMENT ON TABLE audio_integration.response_document_links IS
    'Optional many-to-many semantic links; avoids copying participant features onto document chunks.';
