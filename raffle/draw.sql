INSERT OR IGNORE INTO draw(id, winner)
SELECT 1, id FROM tickets ORDER BY random() LIMIT 1;
SELECT tickets.name, tickets.song, draw.drawn_at FROM draw JOIN tickets ON tickets.id=draw.winner;
