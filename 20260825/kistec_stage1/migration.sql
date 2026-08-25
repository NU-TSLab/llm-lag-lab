BEGIN;

CREATE SCHEMA IF NOT EXISTS external_auxiliary;

CREATE TABLE IF NOT EXISTS external_auxiliary.corpora (
    corpus_id text PRIMARY KEY,
    display_name text NOT NULL,
    source_url text NOT NULL,
    terms_url text NOT NULL,
    citation text NOT NULL,
    language text NOT NULL,
    domain text NOT NULL,
    release_version text,
    access_status text NOT NULL CHECK (access_status IN
        ('metadata_only','registered_download','imported','unavailable')),
    intended_use text NOT NULL,
    prohibited_use text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    registered_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS external_auxiliary.speakers (
    corpus_id text NOT NULL REFERENCES external_auxiliary.corpora(corpus_id),
    external_speaker_id text NOT NULL,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (corpus_id, external_speaker_id)
);

CREATE TABLE IF NOT EXISTS external_auxiliary.tasks (
    corpus_id text NOT NULL REFERENCES external_auxiliary.corpora(corpus_id),
    test_version smallint NOT NULL,
    task_no smallint NOT NULL,
    part_no smallint,
    task_type text,
    preparation_seconds integer,
    response_seconds integer,
    prompt_text text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (corpus_id, test_version, task_no)
);

CREATE TABLE IF NOT EXISTS external_auxiliary.responses (
    corpus_id text NOT NULL REFERENCES external_auxiliary.corpora(corpus_id),
    external_response_id text NOT NULL,
    external_speaker_id text NOT NULL,
    test_version smallint NOT NULL,
    task_no smallint NOT NULL,
    transcript text,
    transcript_tagged text,
    source_checksum text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (corpus_id, external_response_id),
    FOREIGN KEY (corpus_id, external_speaker_id)
        REFERENCES external_auxiliary.speakers(corpus_id, external_speaker_id),
    FOREIGN KEY (corpus_id, test_version, task_no)
        REFERENCES external_auxiliary.tasks(corpus_id, test_version, task_no)
);

CREATE TABLE IF NOT EXISTS external_auxiliary.response_scores (
    corpus_id text NOT NULL,
    external_response_id text NOT NULL,
    task_achievement double precision CHECK (task_achievement BETWEEN 0 AND 5),
    task_delivery double precision CHECK (task_delivery BETWEEN 0 AND 5),
    score_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (corpus_id, external_response_id),
    FOREIGN KEY (corpus_id, external_response_id)
        REFERENCES external_auxiliary.responses(corpus_id, external_response_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS external_auxiliary.speech_tag_counts (
    corpus_id text NOT NULL,
    external_response_id text NOT NULL,
    filler_count integer NOT NULL DEFAULT 0 CHECK (filler_count >= 0),
    repetition_count integer NOT NULL DEFAULT 0 CHECK (repetition_count >= 0),
    self_correction_count integer NOT NULL DEFAULT 0 CHECK (self_correction_count >= 0),
    abandoned_utterance_count integer NOT NULL DEFAULT 0 CHECK (abandoned_utterance_count >= 0),
    pause_2_3s_count integer NOT NULL DEFAULT 0 CHECK (pause_2_3s_count >= 0),
    pause_3s_plus_count integer NOT NULL DEFAULT 0 CHECK (pause_3s_plus_count >= 0),
    unintelligible_count integer NOT NULL DEFAULT 0 CHECK (unintelligible_count >= 0),
    japanese_span_count integer NOT NULL DEFAULT 0 CHECK (japanese_span_count >= 0),
    laughter_count integer NOT NULL DEFAULT 0 CHECK (laughter_count >= 0),
    other_counts jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (corpus_id, external_response_id),
    FOREIGN KEY (corpus_id, external_response_id)
        REFERENCES external_auxiliary.responses(corpus_id, external_response_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS external_auxiliary.import_runs (
    import_id bigserial PRIMARY KEY,
    corpus_id text NOT NULL REFERENCES external_auxiliary.corpora(corpus_id),
    release_version text,
    source_file_name text,
    source_sha256 text,
    speaker_count integer NOT NULL DEFAULT 0,
    response_count integer NOT NULL DEFAULT 0,
    validation jsonb NOT NULL DEFAULT '{}'::jsonb,
    imported_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS external_auxiliary_responses_speaker_idx
    ON external_auxiliary.responses(corpus_id, external_speaker_id);
CREATE INDEX IF NOT EXISTS external_auxiliary_responses_task_idx
    ON external_auxiliary.responses(corpus_id, test_version, task_no);

COMMENT ON SCHEMA external_auxiliary IS
    'External corpora kept separate from internal research labels and embeddings.';
COMMENT ON TABLE external_auxiliary.responses IS
    'Auxiliary responses. Never map external scores directly to internal comprehension labels.';

INSERT INTO external_auxiliary.corpora
    (corpus_id, display_name, source_url, terms_url, citation, language, domain,
     release_version, access_status, intended_use, prohibited_use, metadata)
VALUES
    ('KISTEC', 'The KIT Speaking Test Corpus',
     'https://kitstcorpus.jp', 'https://kitstcorpus.jp/312-2#9-terms-and-conditions',
     'Kanzawa, K., Kobayashi, Y., Lee, J., Mitsunaga, H., Mori, M., Tanaka, Y., & Chika, T. (n.d.). The KIT Speaking Test Corpus (KISTEC). https://kitstcorpus.jp',
     'English spoken by mainly Japanese university learners',
     'computer-based English speaking test', 'tagged Ver. 1.4',
     'metadata_only',
     'Auxiliary pretraining for task achievement, delivery, and disfluency representations.',
     'Do not directly convert TA/TD to internal low/mid/high comprehension labels; do not count KISTEC speakers as internal study participants.',
     '{"public_summary":{"speakers":574,"tasks_per_speaker":9,"responses":5166,"words":290000,"speech_hours":74},"audio_publication":"not_assumed","internal_label_link_allowed":false}'::jsonb)
ON CONFLICT (corpus_id) DO UPDATE SET
    release_version=excluded.release_version,
    intended_use=excluded.intended_use,
    prohibited_use=excluded.prohibited_use,
    metadata=excluded.metadata;

COMMIT;
