# Audio Annotator

This app reads recordings from the `sonic-edge-fra1-e720f7f4dc` Space in Frankfurt, under `d52e282b42abc4978f0fcb17d773f4d7/2026/12/31/`. It expects the recorder’s 24 kHz mono PCM16 WAV files with 44-byte headers. Audio stays in Spaces and the browser loads one recording at a time.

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

Open [the local server](http://127.0.0.1:3000). Run one server at a time against the annotation file.

## Share through Cloudflare

With the production server running and the Cloudflare CLI installed, start a temporary tunnel in another terminal.

```sh
cloudflared tunnel --url http://127.0.0.1:3000
```

Open the printed HTTPS URL on a phone. Anyone with the URL can listen and edit or delete shared annotations. Stop the tunnel with Ctrl+C when finished.

## Annotate

1. Choose a recording. Tap the spectrogram twice to set the boundaries, or drag across a range. During playback, each **Set** button marks its boundary at the playhead.
2. Use **Zoom to selection** to inspect a region. Tap again to refine the range, type seconds or `mm:ss.sss`, or use the ± buttons for 10 ms changes. **Fit** restores the whole recording.
3. Preview with **Play selection**, enter a label, then choose **Add label**. Intervals can overlap. Use the controls on each row to replay, edit, or delete it.

Changes save to `data/annotations.json` on the server computer. Keys are the full Spaces object names. Each entry has an ID, a label, and start and end times in seconds from the recording’s beginning. Back up this file to keep the annotations. A stale save is rejected if someone else changed the same recording. Copy any draft before reloading.

Run `npm test` for the API and file-storage checks and `npm run lint` for linting.
