-- One-time migration for the original name-only tickets.
ALTER TABLE tickets ADD COLUMN song TEXT;
