--
-- PostgreSQL database dump
--

-- Dumped from database version 15.12 (Ubuntu 15.12-1.pgdg24.04+1)
-- Dumped by pg_dump version 15.12 (Ubuntu 15.12-1.pgdg24.04+1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: vector; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;


--
-- Name: EXTENSION vector; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.documents (
    id integer NOT NULL,
    content text,
    embedding public.vector(2048),
    metadata_id integer
);


--
-- Name: documents_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.documents_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: documents_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.documents_id_seq OWNED BY public.documents.id;


--
-- Name: general_sentence_difficulty; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.general_sentence_difficulty (
    id integer NOT NULL,
    text text NOT NULL,
    difficulty integer NOT NULL,
    vector public.vector(2048),
    CONSTRAINT general_sentence_difficulty_difficulty_check CHECK (((difficulty >= 1) AND (difficulty <= 3)))
);


--
-- Name: general_sentence_difficulty_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.general_sentence_difficulty_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: general_sentence_difficulty_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.general_sentence_difficulty_id_seq OWNED BY public.general_sentence_difficulty.id;


--
-- Name: langchain_pg_collection; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.langchain_pg_collection (
    name character varying,
    cmetadata json,
    uuid uuid NOT NULL
);


--
-- Name: langchain_pg_embedding; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.langchain_pg_embedding (
    collection_id uuid,
    embedding public.vector,
    document character varying,
    cmetadata json,
    custom_id character varying,
    uuid uuid NOT NULL
);


--
-- Name: metadata; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.metadata (
    id integer NOT NULL,
    title text,
    author text,
    affiliation text,
    publication_date text,
    pdf_name text
);


--
-- Name: metadata_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.metadata_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: metadata_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.metadata_id_seq OWNED BY public.metadata.id;


--
-- Name: sentence_difficulty; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sentence_difficulty (
    id integer NOT NULL,
    text text NOT NULL,
    difficulty integer,
    vector public.vector(2048),
    CONSTRAINT sentence_difficulty_difficulty_check CHECK (((difficulty >= 1) AND (difficulty <= 3)))
);


--
-- Name: sentence_difficulty_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.sentence_difficulty_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: sentence_difficulty_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.sentence_difficulty_id_seq OWNED BY public.sentence_difficulty.id;


--
-- Name: technical_terms; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.technical_terms (
    id bigint NOT NULL,
    term text NOT NULL,
    frequency integer DEFAULT 0 NOT NULL,
    difficulty smallint GENERATED ALWAYS AS (
CASE
    WHEN (frequency >= 10) THEN 1
    WHEN (frequency >= 3) THEN 2
    ELSE 3
END) STORED,
    embedding public.vector(2048) NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    freq_level smallint,
    specialized_vocab_difficulty_q33 smallint
);


--
-- Name: technical_terms_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.technical_terms_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: technical_terms_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.technical_terms_id_seq OWNED BY public.technical_terms.id;


--
-- Name: technical_terms_stage; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.technical_terms_stage (
    term text NOT NULL,
    frequency integer NOT NULL,
    source text
);


--
-- Name: vocab_difficulty; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.vocab_difficulty (
    id integer NOT NULL,
    lemma text NOT NULL,
    source text NOT NULL,
    difficulty integer NOT NULL,
    vector public.vector(2048),
    pos text
);


--
-- Name: vocab_difficulty_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.vocab_difficulty_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: vocab_difficulty_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.vocab_difficulty_id_seq OWNED BY public.vocab_difficulty.id;


--
-- Name: documents id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.documents ALTER COLUMN id SET DEFAULT nextval('public.documents_id_seq'::regclass);


--
-- Name: general_sentence_difficulty id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.general_sentence_difficulty ALTER COLUMN id SET DEFAULT nextval('public.general_sentence_difficulty_id_seq'::regclass);


--
-- Name: metadata id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.metadata ALTER COLUMN id SET DEFAULT nextval('public.metadata_id_seq'::regclass);


--
-- Name: sentence_difficulty id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sentence_difficulty ALTER COLUMN id SET DEFAULT nextval('public.sentence_difficulty_id_seq'::regclass);


--
-- Name: technical_terms id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.technical_terms ALTER COLUMN id SET DEFAULT nextval('public.technical_terms_id_seq'::regclass);


--
-- Name: vocab_difficulty id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vocab_difficulty ALTER COLUMN id SET DEFAULT nextval('public.vocab_difficulty_id_seq'::regclass);


--
-- Name: documents documents_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.documents
    ADD CONSTRAINT documents_pkey PRIMARY KEY (id);


--
-- Name: general_sentence_difficulty general_sentence_difficulty_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.general_sentence_difficulty
    ADD CONSTRAINT general_sentence_difficulty_pkey PRIMARY KEY (id);


--
-- Name: langchain_pg_collection langchain_pg_collection_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.langchain_pg_collection
    ADD CONSTRAINT langchain_pg_collection_pkey PRIMARY KEY (uuid);


--
-- Name: langchain_pg_embedding langchain_pg_embedding_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.langchain_pg_embedding
    ADD CONSTRAINT langchain_pg_embedding_pkey PRIMARY KEY (uuid);


--
-- Name: metadata metadata_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.metadata
    ADD CONSTRAINT metadata_pkey PRIMARY KEY (id);


--
-- Name: sentence_difficulty sentence_difficulty_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sentence_difficulty
    ADD CONSTRAINT sentence_difficulty_pkey PRIMARY KEY (id);


--
-- Name: technical_terms technical_terms_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.technical_terms
    ADD CONSTRAINT technical_terms_pkey PRIMARY KEY (id);


--
-- Name: metadata unique_pdf_name; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.metadata
    ADD CONSTRAINT unique_pdf_name UNIQUE (pdf_name);


--
-- Name: vocab_difficulty vocab_difficulty_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.vocab_difficulty
    ADD CONSTRAINT vocab_difficulty_pkey PRIMARY KEY (id);


--
-- Name: uq_technical_terms_term_ci; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_technical_terms_term_ci ON public.technical_terms USING btree (lower(term));


--
-- Name: langchain_pg_embedding langchain_pg_embedding_collection_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.langchain_pg_embedding
    ADD CONSTRAINT langchain_pg_embedding_collection_id_fkey FOREIGN KEY (collection_id) REFERENCES public.langchain_pg_collection(uuid) ON DELETE CASCADE;


--
-- Name: SCHEMA public; Type: ACL; Schema: -; Owner: -
--

GRANT USAGE ON SCHEMA public TO "ts-lab";


--
-- Name: TABLE documents; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.documents TO "ts-lab";


--
-- Name: TABLE general_sentence_difficulty; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.general_sentence_difficulty TO "ts-lab";


--
-- Name: TABLE langchain_pg_collection; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.langchain_pg_collection TO "ts-lab";


--
-- Name: TABLE langchain_pg_embedding; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.langchain_pg_embedding TO "ts-lab";


--
-- Name: TABLE metadata; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.metadata TO "ts-lab";


--
-- Name: TABLE sentence_difficulty; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.sentence_difficulty TO "ts-lab";


--
-- Name: TABLE technical_terms; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.technical_terms TO "ts-lab";


--
-- Name: TABLE technical_terms_stage; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.technical_terms_stage TO "ts-lab";


--
-- Name: TABLE vocab_difficulty; Type: ACL; Schema: public; Owner: -
--

GRANT SELECT ON TABLE public.vocab_difficulty TO "ts-lab";


--
-- Name: DEFAULT PRIVILEGES FOR TABLES; Type: DEFAULT ACL; Schema: public; Owner: -
--

ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public GRANT SELECT ON TABLES  TO "ts-lab";


--
-- PostgreSQL database dump complete
--

