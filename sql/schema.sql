-- Schema for the finance RAG project (PostgreSQL + pgvector).
-- Safe to run more than once.

create extension if not exists vector;

-- One row per source document (for example, one SEC filing).
create table if not exists filings (
  filing_id   text primary key,          -- for example an SEC accession number
  company     text not null,
  cik         text,
  form        text,                      -- 10-K, 10-Q, annual report, ...
  fiscal_year int,
  period_end  date,
  source_url  text,
  ingested_at timestamptz not null default now()
);
-- Added for idempotent loading (ADR 0007): a document is reloaded only when its file
-- or the processing pipeline changes.
alter table filings add column if not exists source_sha256 text;
alter table filings add column if not exists pipeline_version text;

-- Maps raw reporting tags (for example XBRL tags) to one normalized concept name.
create table if not exists concept_aliases (
  raw_tag text primary key,
  concept text not null
);

-- Structured numbers. "source" records where each number came from.
create table if not exists facts (
  fact_id      bigserial primary key,
  filing_id    text not null references filings(filing_id) on delete cascade,
  concept      text not null,            -- normalized, for example revenue
  raw_tag      text,                     -- original tag
  period_start date,
  period_end   date,
  value        numeric not null,
  unit         text,
  source       text not null check (source in ('xbrl', 'pdf_table')),
  page         int,
  confidence   real
);
create index if not exists facts_lookup on facts (concept, filing_id);

-- Text chunks from documents. The vector size (384) matches the
-- BAAI/bge-small-en-v1.5 embedding model. Change both together.
create table if not exists chunks (
  chunk_id  bigserial primary key,
  filing_id text not null references filings(filing_id) on delete cascade,
  page      int,
  section   text,
  text      text not null,
  context   text,                        -- short generated description of the chunk
  embedding vector(384),
  tsv       tsvector generated always as
            (to_tsvector('english', coalesce(context, '') || ' ' || text)) stored
);
create index if not exists chunks_tsv on chunks using gin (tsv);
-- HNSW (Hierarchical Navigable Small World) index for fast vector search.
create index if not exists chunks_embedding on chunks using hnsw (embedding vector_cosine_ops);

-- Audit trail: one row per tool call made by the agent.
create table if not exists audit_log (
  id             bigserial primary key,
  ts             timestamptz not null default now(),
  question       text,
  tool           text not null,
  input          jsonb,
  output_summary jsonb,
  latency_ms     int
);

-- Governance (ADR 0017) ---------------------------------------------------------------

-- Document access tier. The default keeps every loaded filing public.
alter table filings add column if not exists access_tier text not null default 'public'
  check (access_tier in ('public', 'internal', 'restricted'));

-- Who made each tool call.
alter table audit_log add column if not exists principal text;
alter table audit_log add column if not exists role text;

-- Answers that a person must check before they are trusted.
create table if not exists review_queue (
  review_id        bigserial primary key,
  created_at       timestamptz not null default now(),
  principal        text not null default 'anonymous',
  role             text not null default 'public',
  question         text not null,
  answer           text not null,
  status           text not null default 'pending'
                   check (status in ('pending', 'approved', 'rejected', 'edited')),
  reasons          text[] not null,
  evidence_summary jsonb not null,
  reviewer         text,
  reviewed_at      timestamptz,
  corrected_answer text,
  reviewer_note    text
);
create index if not exists review_queue_pending on review_queue (created_at, review_id)
  where status = 'pending';

-- Row-level security. The application sets three transaction-local settings
-- (finrag.tiers, finrag.company_scope, finrag.companies) with set_config(..., true).
-- Without them only public filings are visible.
create or replace function finrag_filing_visible(tier text, company_name text)
returns boolean language sql stable as $$
  select tier = any(string_to_array(
           coalesce(nullif(current_setting('finrag.tiers', true), ''), 'public'), ','))
     and (coalesce(nullif(current_setting('finrag.company_scope', true), ''), 'all') = 'all'
          or exists (
            select 1 from jsonb_array_elements_text(
              coalesce(nullif(current_setting('finrag.companies', true), ''), '[]')::jsonb
            ) as allowed(name) where allowed.name = lower(company_name)))
$$;

-- Bank of Canada Valet time series (one row per series and date).
create table if not exists rate_observations (
  series_id  text not null,
  obs_date   date not null,
  value      numeric not null,
  fetched_at timestamptz not null default now(),
  primary key (series_id, obs_date)
);

-- SEC Form N-PORT: one row per fund report in a quarterly data set, then its holdings of
-- FinanceBench companies only.
create table if not exists nport_funds (
  accession_number  text primary key,
  quarter           text not null,       -- data set key, for example 2026q3
  series_id         text not null,
  series_name       text,
  registrant_name   text,
  submission_type   text,
  report_date       date,                -- date the holdings are reported as of
  fiscal_year_end   date,
  filing_date       date,
  total_assets      numeric,
  net_assets        numeric,
  loaded_at         timestamptz not null default now()
);
create index if not exists nport_funds_series on nport_funds (series_id, report_date);

create table if not exists nport_holdings (
  accession_number   text not null references nport_funds (accession_number) on delete cascade,
  holding_id         text not null,
  company            text not null,      -- FinanceBench company, matched by CUSIP
  issuer_name        text,
  issuer_lei         text,
  issuer_cusip       text,
  issuer_title       text,
  balance            numeric,
  unit               text,
  currency_code      text,
  value_usd          numeric,
  pct_net_assets     numeric,
  asset_category     text,
  investment_country text,
  primary key (accession_number, holding_id)
);
create index if not exists nport_holdings_company on nport_holdings (company);

alter table filings enable row level security;
alter table chunks enable row level security;
alter table facts enable row level security;

do $$
begin
  if not exists (select 1 from pg_roles where rolname = 'finrag_app') then
    create role finrag_app nologin nobypassrls;
  end if;
end $$;
grant finrag_app to current_user;
grant usage on schema public to finrag_app;
grant select on filings, chunks, facts, concept_aliases to finrag_app;
grant select on rate_observations, nport_funds, nport_holdings to finrag_app;
grant execute on function finrag_filing_visible(text, text) to finrag_app;

do $$
begin
  if not exists (select 1 from pg_policies
                 where schemaname = 'public' and tablename = 'filings'
                   and policyname = 'filings_select') then
    create policy filings_select on filings for select to finrag_app
      using (finrag_filing_visible(access_tier, company));
  end if;
  if not exists (select 1 from pg_policies
                 where schemaname = 'public' and tablename = 'chunks'
                   and policyname = 'chunks_select') then
    create policy chunks_select on chunks for select to finrag_app
      using (exists (select 1 from filings f where f.filing_id = chunks.filing_id));
  end if;
  if not exists (select 1 from pg_policies
                 where schemaname = 'public' and tablename = 'facts'
                   and policyname = 'facts_select') then
    create policy facts_select on facts for select to finrag_app
      using (exists (select 1 from filings f where f.filing_id = facts.filing_id));
  end if;
end $$;
