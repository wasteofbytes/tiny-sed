# Audio Annotator

This app reads recordings from the `sonic-edge-fra1-e720f7f4dc` Space in Frankfurt, under `d52e282b42abc4978f0fcb17d773f4d7/YYYY/MM/DD/`. It expects the recorder’s 24 kHz mono PCM16 WAV files with 44-byte headers. Audio stays in Spaces and the browser loads one recording at a time.

## Run locally

This setup was tested with Node.js 22.24 and npm. From the repository root, run

```sh
cd apps/annotator
npm ci
```

The local workspace already has a Git-ignored `.env` in this directory. For a fresh checkout, put a bucket-scoped read-only Spaces key pair in that file.

```dotenv
SPACES_ACCESS_KEY=...
SPACES_SECRET_KEY=...
```

The app does not use a DigitalOcean account token. Revoke the temporary key in DigitalOcean when retiring this setup.

For development, run `npm run dev` and open [the Vite app](http://127.0.0.1:5173). For a production build, run

```sh
npm run build
npm start
```

Open [the local server](http://127.0.0.1:3000). Run one server at a time against the annotation directory.

## Share through Cloudflare

With the production server running and the Cloudflare CLI installed, start a temporary tunnel in another terminal.

```sh
cloudflared tunnel --url http://127.0.0.1:3000
```

Open the printed HTTPS URL on a phone. Anyone with the URL can listen and edit or delete shared annotations. Stop the tunnel with Ctrl+C when finished.

## Annotate

1. Pick a date and recording. The date defaults to today in UTC. The first recording opens automatically.
2. Use **Previous**, **Next** or the **Clip** picker to choose a five-second clip. **Play** previews exactly the interval shown in the spectrogram. Any shorter remainder at the end of a recording is skipped.
3. Enter a sound and press **Add** or Enter. Repeat for each sound you hear. Tap a label to remove it. Each change saves automatically.
4. Choose **Mark reviewed without labels** to record an empty review. Removing the last label also leaves an empty review. **Clear review** removes the entry and marks the clip unreviewed.

A check mark in the clip picker means the clip has been reviewed. If another browser changes the same recording, the server rejects the stale save. Copy your draft before reloading.

## Confirm a prediction

On some unreviewed clips, the player suggests `no_activity`. Listen for quiet events before accepting. **Confirm Prediction** saves the suggested label and moves to the next clip in this recording. On the last clip it stays put. To ignore a suggestion, enter your own labels as usual. A failed save keeps the current clip open.

The server trains a small logistic regression model in the background on every startup. Restart the server and reload the page to include new reviews. Confirmed predictions count as ordinary reviews. Only clips labeled solely `no_activity` count as inactive. Other labeled clips count as active. Empty reviews and unreviewed clips are excluded.

The first run downloads each labeled recording from Spaces. The server caches only numeric features under the Git-ignored `data/features-v1/` directory and checks recording ETags for changes. The browser gets the fitted coefficients and threshold from `GET /api/model` and scores the audio already loaded for playback. Manual annotation remains available during training or if training fails.

Validation holds out entire recordings. Within each training split, the model chooses the threshold with the most suggestions at 95% or higher precision, considering scores of at least 0.90. The server enables suggestions only if the held-out results reach 95% precision with at least 20 suggestions across two or more recordings. The startup log includes precision, recall, coverage and the recording and time of each false suggestion. Performance on new days may differ.

The repository's January 1 reviews are already migrated. For older local copies, stop the server and run `node migrate.mjs` once. It replaces `silence` and `noise` with `no_activity` when they are the only labels. For mixed clips it keeps the event labels.

## Local results

The server writes one JSON array per day in `data/annotations/YYYY-MM-DD.json`. Each entry identifies a clip by its full Spaces object name and its start time. Times are offsets from the beginning of the recording in `MM:SS.ss`.

```json
[
  {
    "name": "d52e282b42abc4978f0fcb17d773f4d7/2027/01/01/074500.000000000-d3119016db4c8821.wav",
    "start": "03:10.00",
    "end": "03:15.00",
    "labels": ["speech", "kettle"]
  }
]
```

Daily files are sorted by recording and start time. From `apps/annotator`, use `git add data/annotations/2027-01-01.json` to stage a day's results. Audio, analysis output and the unused legacy `data/annotations.json` stay ignored.

Run `npm test` for the clip, API and storage checks and `npm run lint` for linting.
