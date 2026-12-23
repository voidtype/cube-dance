# Midnight song raffle

The event page sends entries to a Cloudflare Worker. D1 stores a name, its normalised form, a song choice, a random browser identifier and entry time. Only organisers with Cloudflare access can list tickets and run the draw. The public route only accepts submissions. A shared event passphrase and unique names and browser IDs discourage repeats but cannot establish identity. Two guests sharing a device or name should speak to an organiser.

## On the night

From this directory, use Wrangler with the event account. To check the count without printing guest names, run

```sh
wrangler d1 execute stumpy-midnight-2026 --remote --command 'SELECT count(*) FROM tickets'
```

**Only run this when ready to close entries and pick a winner.** In the authenticated D1 console, run the two statements from [draw.sql](draw.sql) in order. Alternatively use the following command in a private terminal.

```sh
wrangler d1 execute stumpy-midnight-2026 --remote --command "$(cat draw.sql)"
```

An empty box leaves the raffle open. The first nonempty draw closes entries. Repeating it reads the same winner. The result shows the name and song. An early entry without a song can be completed once from the same browser using the original name and passphrase. If a winning ticket still has no song, ask the winner for their choice. Keep the result and names off public logs. Remove the database once the organisers no longer need the entries.

## Maintenance

For an older database without a song column, apply `add-song.sql` once before updating the Worker. Fresh databases use `schema.sql` directly. The Worker deploys separately from GitHub Pages. Use `wrangler deploy` here for changes. To rotate the server passphrase, use the interactive `wrangler secret put EVENT_PASSPHRASE`. The Set Times passphrase is managed separately. Never put either secret into the repository.

## Test locally

Copy this directory without hidden files into a fresh temporary folder. In the copy, run

```sh
wrangler d1 execute stumpy-midnight-2026 --local --file=schema.sql
wrangler dev --local --port 8796 --var EVENT_PASSPHRASE:rehearsal
```

In a second terminal in that same folder, run `node test.mjs`. This fills and closes only the local test raffle.
