-- DuckDB serving layer: zero-copy views over the Parquet lake.
-- {{lake}} is replaced with the absolute lake path by idp.serve.
-- The T+1 cutoff is read from settlement_state on every query, so a view can
-- never serve a row newer than the last settlement run — even if a bad file
-- somehow reached the curated layer.

CREATE OR REPLACE VIEW settlement_state AS
SELECT * FROM read_parquet('{{lake}}/meta/settlement_state.parquet');

CREATE OR REPLACE VIEW trading_calendar AS
SELECT * FROM read_parquet('{{lake}}/meta/trading_calendar.parquet');

CREATE OR REPLACE VIEW companies AS
SELECT * FROM read_parquet('{{lake}}/curated/registry/companies.parquet');

CREATE OR REPLACE VIEW listings AS
SELECT * FROM read_parquet('{{lake}}/curated/registry/listings.parquet');

CREATE OR REPLACE VIEW corporate_actions AS
SELECT * FROM read_parquet('{{lake}}/curated/registry/corporate_actions.parquet');

CREATE OR REPLACE VIEW fundamentals_pit AS
SELECT * FROM read_parquet('{{lake}}/curated/registry/fundamentals.parquet');

CREATE OR REPLACE VIEW adjustment_factors AS
SELECT * FROM read_parquet('{{lake}}/curated/factors/adjustment_factors.parquet');

CREATE OR REPLACE VIEW recon_breaks AS
SELECT * FROM read_parquet('{{lake}}/curated/recon/recon_breaks.parquet');

CREATE OR REPLACE VIEW eod_quality AS
SELECT * FROM read_parquet('{{lake}}/curated/quality/eod_quality.parquet');

CREATE OR REPLACE VIEW ingest_log AS
SELECT * FROM read_parquet('{{lake}}/audit/ingest_log/*.parquet', union_by_name = true);

CREATE OR REPLACE VIEW quarantine AS
SELECT * FROM read_parquet('{{lake}}/quarantine/parts/*.parquet', union_by_name = true);

-- Raw feed lineage: includes non-final rows and rows the T+1 gate rejected are absent.
CREATE OR REPLACE VIEW eod_raw AS
SELECT * FROM read_parquet('{{lake}}/raw/eod/month=*/part-000.parquet', hive_partitioning = true);

-- Curated, T+1-safe, split-adjusted EOD. Defence in depth on the cutoff.
CREATE OR REPLACE VIEW eod AS
SELECT * EXCLUDE (month)
FROM read_parquet('{{lake}}/curated/eod_equity/month=*/part-000.parquet', hive_partitioning = true)
WHERE trade_date <= (SELECT cutoff_date FROM settlement_state);

CREATE OR REPLACE VIEW latest_eod AS
SELECT * FROM eod WHERE trade_date = (SELECT max(trade_date) FROM eod);

CREATE OR REPLACE VIEW returns_1d AS
SELECT
    exchange, isin, symbol, trade_date, close, close_adj,
    lag(close_adj) OVER (PARTITION BY exchange, isin ORDER BY trade_date) AS prev_close_adj,
    close_adj / NULLIF(lag(close_adj) OVER (PARTITION BY exchange, isin ORDER BY trade_date), 0) - 1 AS ret_1d
FROM eod;

-- Point-in-time accessors: call with a date to get the world as it was known then.
CREATE OR REPLACE MACRO company_asof(d) AS TABLE
SELECT * FROM companies
WHERE CAST(d AS DATE) >= valid_from AND CAST(d AS DATE) < valid_to;

CREATE OR REPLACE MACRO listing_asof(d) AS TABLE
SELECT * FROM listings
WHERE CAST(d AS DATE) >= valid_from AND CAST(d AS DATE) < valid_to;

CREATE OR REPLACE MACRO fundamentals_asof(d) AS TABLE
SELECT * FROM fundamentals_pit WHERE filed_at <= CAST(d AS DATE);
