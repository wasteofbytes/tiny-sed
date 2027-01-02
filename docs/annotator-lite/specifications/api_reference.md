# Annotator Lite API reference

No authentication required.

## List recordings

**URL** `GET /api/files/{year}/{month}/{day}`

**Path parameters**

| Name | Type | Description |
| --- | --- | --- |
| `year` | string | UTC recording year, `YYYY`. |
| `month` | string | UTC recording month, `01`–`12`. |
| `day` | string | UTC day of month, `01`–`31`. |

**Query parameters** None

**Request payload** None

**Response payload** `200 OK` · `application/json`

```json
{
  "data": [
    "074500.wav"
  ]
}
```

## Get recording metadata

**URL** `GET /api/files/{year}/{month}/{day}/{filename}/metadata`

**Path parameters**

| Name | Type | Description |
| --- | --- | --- |
| `year` | string | UTC recording year, `YYYY`. |
| `month` | string | UTC recording month, `01`–`12`. |
| `day` | string | UTC day of month, `01`–`31`. |
| `filename` | string | Case-sensitive WAV filename encoded as one URL segment. |

**Query parameters** None

**Request payload** None

**Response payload** `200 OK` · `application/json`

`duration_seconds` includes trailing audio. `clip_count` covers only complete ten-second clips. `stft` describes one clip’s spectrogram.

```json
{
  "date": "2026-12-31",
  "filename": "074500.wav",
  "recorded_at": "2026-12-31T07:45:00Z",
  "duration_seconds": 52.75,
  "sample_count": 1266000,
  "sample_rate_hz": 24000,
  "channels": 1,
  "sample_format": "pcm_s16le",
  "clip_seconds": 10,
  "clip_count": 5,
  "stft": {
    "fft_size": 1024,
    "window": "hann_periodic",
    "hop_samples": 512,
    "frame_count": 469,
    "bin_count": 513,
    "layout": "frame_major",
    "encoding": "uint8",
    "db_floor": -127.5,
    "db_step": 0.5
  }
}
```

## Get clip audio

**URL** `GET /api/files/{year}/{month}/{day}/{filename}?start={start}&end={end}&type={type}`

**Path parameters**

| Name | Type | Description |
| --- | --- | --- |
| `year` | string | UTC recording year, `YYYY`. |
| `month` | string | UTC recording month, `01`–`12`. |
| `day` | string | UTC day of month, `01`–`31`. |
| `filename` | string | Case-sensitive WAV filename encoded as one URL segment. |

**Query parameters**

| Name | Type | Required | Description |
| --- | --- | --- | --- |
| `start` | integer | Yes | Inclusive offset in seconds from the recording start. A nonnegative multiple of 10. |
| `end` | integer | Yes | Exclusive offset in seconds. Must equal `start + 10` and stay within the recording. |
| `type` | string | Yes | `original` for unmodified samples or `normalized` for volume-leveled playback. |

**Request payload** None

**Response payload** `200 OK` · `audio/wav`

One ten-second WAV file, 24 kHz mono, signed 16-bit little-endian PCM. The 480,044 bytes include a 44-byte WAV header.

## Get clip spectrogram

**URL** `GET /api/files/{year}/{month}/{day}/{filename}/spectrogram?start={start}&end={end}`

**Path parameters**

| Name | Type | Description |
| --- | --- | --- |
| `year` | string | UTC recording year, `YYYY`. |
| `month` | string | UTC recording month, `01`–`12`. |
| `day` | string | UTC day of month, `01`–`31`. |
| `filename` | string | Case-sensitive WAV filename encoded as one URL segment. |

**Query parameters**

| Name | Type | Required | Description |
| --- | --- | --- | --- |
| `start` | integer | Yes | Inclusive offset in seconds from the recording start. A nonnegative multiple of 10. |
| `end` | integer | Yes | Exclusive offset in seconds. Must equal `start + 10` and stay within the recording. |

**Request payload** None

**Response payload** `200 OK` · `application/octet-stream`

The original clip’s STFT magnitudes occupy 469 consecutive frames of 513 unsigned bytes each (240,597 bytes, no header). The first frame is centered at `start`. Frames are 512 samples apart at 24 kHz. Bins run from 0 to 12,000 Hz in 23.4375 Hz steps. Bytes 0–255 represent −127.5 to 0 dBFS in 0.5 dB steps.

## List annotations

**URL** `GET /api/files/{year}/{month}/{day}/{filename}/data`

**Path parameters**

| Name | Type | Description |
| --- | --- | --- |
| `year` | string | UTC recording year, `YYYY`. |
| `month` | string | UTC recording month, `01`–`12`. |
| `day` | string | UTC day of month, `01`–`31`. |
| `filename` | string | Case-sensitive WAV filename encoded as one URL segment. |

**Query parameters** None

**Request payload** None

**Response payload** `200 OK` · `application/json`

Each entry covers ten seconds, with `start` inclusive and `end` exclusive in recording-relative seconds. Entries are ordered by `start`. Unreviewed clips are absent. Both `activity` and `no_activity` count as reviews.

```json
{
  "data": [
    { "start": 0, "end": 10, "label": "no_activity" },
    { "start": 20, "end": 30, "label": "activity" }
  ]
}
```

## Save an annotation

**URL** `PUT /api/files/{year}/{month}/{day}/{filename}/data`

**Path parameters**

| Name | Type | Description |
| --- | --- | --- |
| `year` | string | UTC recording year, `YYYY`. |
| `month` | string | UTC recording month, `01`–`12`. |
| `day` | string | UTC day of month, `01`–`31`. |
| `filename` | string | Case-sensitive WAV filename encoded as one URL segment. |

**Query parameters** None

**Request payload** `application/json`

Send `label`, `start` and `end`. Use `activity` for an audible event, including speech, or `no_activity` for silence or background noise without an event.

Offsets are whole seconds from the recording start. The inclusive `start` must be a nonnegative multiple of 10. The exclusive `end` must equal `start + 10` and stay within the recording.

```json
{ "label": "activity", "start": 10, "end": 20 }
```

**Response payload** `201 Created` for a new annotation or `200 OK` for a replacement or repeat · `application/json`

Each clip has one shared label. The latest save wins.

```json
{ "label": "activity", "start": 10, "end": 20 }
```
