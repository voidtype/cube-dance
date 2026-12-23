CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  owner TEXT UNIQUE NOT NULL,
  pin TEXT UNIQUE,
  agent TEXT UNIQUE,
  expires INTEGER NOT NULL,
  revision INTEGER NOT NULL DEFAULT 1,
  draft TEXT NOT NULL,
  preview TEXT
);
CREATE INDEX IF NOT EXISTS expires ON sessions(expires);

-- Submissions survive disconnect. No keys, draft history or chat are retained here.
CREATE TABLE IF NOT EXISTS submissions (
  receipt INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  created INTEGER NOT NULL DEFAULT (unixepoch()),
  credit TEXT NOT NULL,
  title TEXT NOT NULL,
  song TEXT NOT NULL,
  source TEXT NOT NULL,
  UNIQUE(session_id, revision)
);

CREATE TABLE IF NOT EXISTS review_queue (
  receipt INTEGER PRIMARY KEY REFERENCES submissions(receipt),
  retry_at INTEGER NOT NULL DEFAULT 0,
  pr INTEGER
);
CREATE INDEX IF NOT EXISTS pending_reviews ON review_queue(retry_at) WHERE pr IS NULL;
CREATE TRIGGER IF NOT EXISTS queue_review AFTER INSERT ON submissions
BEGIN
  INSERT INTO review_queue(receipt) VALUES(new.receipt);
END;
