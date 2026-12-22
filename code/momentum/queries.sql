-- name: schema
CREATE TABLE IF NOT EXISTS prices (
    day    TEXT NOT NULL,
    ticker TEXT NOT NULL,
    close  REAL NOT NULL,          -- adjusted for splits and dividends
    PRIMARY KEY (ticker, day)
);

-- name: month_end_returns
-- Last trading day of each month per fund, then the change from the prior month.
WITH ranked AS (
    SELECT ticker, day, close, substr(day, 1, 7) AS month,
           ROW_NUMBER() OVER (PARTITION BY ticker, substr(day, 1, 7) ORDER BY day DESC) AS rn
    FROM prices
),
month_end AS (SELECT ticker, month, close FROM ranked WHERE rn = 1),
lagged AS (
    SELECT ticker, month, close,
           LAG(close) OVER (PARTITION BY ticker ORDER BY month) AS prior
    FROM month_end
)
SELECT month, ticker, close / prior - 1 AS ret
FROM lagged
WHERE prior IS NOT NULL
ORDER BY month, ticker;

-- name: coverage
SELECT ticker, MIN(day) AS first_day, MAX(day) AS last_day, COUNT(*) AS days
FROM prices GROUP BY ticker ORDER BY ticker;
