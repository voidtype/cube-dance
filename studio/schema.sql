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
