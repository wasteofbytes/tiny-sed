# Audio Annotator Lite

Lite reviews the same recordings as [Audio Annotator](../annotator/README.md) in complete three-second clips. It shares the main app’s dependencies, shadcn components and read-only Spaces credentials in `../annotator/.env`. Each app has its own server, reviews and feature cache.

## Run locally

Use Node.js 22.24 or newer. From the repository root, install the main app’s dependencies once, then start Lite.

```sh
cd apps/annotator-lite
npm ci --prefix ../annotator
npm run build
npm start
```

Open [Lite](http://127.0.0.1:3001). For development, use `npm run dev` on [port 5174](http://127.0.0.1:5174). Run one Lite server at a time to keep saves consistent. The main app can run alongside Lite.

## Review a day

Pick a date or keep today’s UTC date. Lite plays the first unreviewed clip. If your browser blocks autoplay, tap **Start audio**. Use **Replay** to hear the clip again.

Start with your earphone volume low. Lite reduces low-frequency rumble, adjusts each clip's playback level and limits peaks before it plays. Very quiet clips may stay quieter because the boost is capped. The original recording, spectrogram and model inputs stay unchanged.

Tap one label to save and advance to the next unreviewed clip across the day’s recordings. Lite pauses for half a second before playback. **Replay** starts immediately. Use **Previous** to correct a label.

- **Speech** applies whenever speech is audible, even over other activity.
- **Activity** covers other events without speech.
- **No Activity** covers silence and background noise without an event.

Each save updates `data/annotations/YYYY-MM-DD.json` with the full recording key, recording-relative start and end times, and one label in `labels`. Git tracks these files when you add and commit them manually. Temporary files and cached features are ignored.

## Suggestions

On startup, Lite trains in the background using only its own reviews. Restart the server to include new reviews. It tests each label on whole recordings excluded from training and threshold selection. A label needs at least 80% precision across at least 20 suggestions from at least two recordings. Future precision can differ.

Only the highest-scoring label can show a star and **Suggested**. The buttons stay neutral until the model has enough evidence. Suggestions never save automatically.

Run `npm test` and `npm run lint` here and in `../annotator` when changing shared code.
