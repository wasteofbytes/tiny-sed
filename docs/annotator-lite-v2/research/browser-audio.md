# Audible playback and spectrogram replay

**Attempt playback once on first load and once when advancing after a successful save. Keep the spectrogram available for replay throughout.** A browser can refuse either automatic start. A blocked or slow start should never stall annotation or trigger another save.

## What browsers document

[HTML leaves playback permission to the browser and operating system](https://html.spec.whatwg.org/multipage/media.html#allowed-to-play). A save followed by a 500 ms timer supplies no new user gesture. [Sticky activation records prior interaction, while transient activation can expire or be consumed](https://html.spec.whatwg.org/multipage/interaction.html#tracking-user-activation). The elapsed time alone cannot predict the outcome.

| Browser | First visit without interaction | After the save and 500 ms |
| --- | --- | --- |
| Desktop Chromium | Expect possible blocking. [Chrome allows exceptions](https://developer.chrome.com/blog/autoplay/) for high media engagement and installed web apps. | A previous click or key action can suffice. [Chromium checks sticky activation](https://github.com/chromium/chromium/blob/main/third_party/blink/renderer/core/html/media/autoplay_policy.cc#L82-L117). |
| Safari on macOS | [Safari blocks audible autoplay on most sites](https://webkit.org/blog/7734/auto-play-policy-changes-for-macos/) and offers site settings. | Reuse one audio element and change its source. WebKit documents per-element grants, so a fresh element may need another gesture. |
| Safari on iOS | [WebKit advises a direct gesture](https://webkit.org/blog/6784/new-video-policies-for-ios/) for audible media. | A timer callback falls outside the direct handler WebKit describes. Allow for another tap. |
| Desktop Firefox | [Firefox blocks audible autoplay by default](https://support.mozilla.org/en-US/kb/block-autoplay), with site overrides. | [Firefox defaults to sticky activation](https://github.com/mozilla-firefox/firefox/blob/main/modules/libpref/init/StaticPrefList.yaml#L11795-L11806), so earlier interaction can permit a delayed start. |

## Playback and recovery

1. **Track each attempt.** Handle both outcomes of [`audio.play()`](https://html.spec.whatwg.org/multipage/media.html#dom-media-play). Show “Starting…” while pending. Playback can be waiting for data even after `play` fires. Use fulfillment to confirm the current request started. Keep replay enabled throughout. A delay alone says nothing about permission.
2. **Offer replay.** For `NotAllowedError`, show “Tap the spectrogram or press Enter to play.” For `NotSupportedError` or a media error, report that the clip could not play. Make the spectrogram a [labelled button supporting Enter and Space](https://www.w3.org/WAI/ARIA/apg/patterns/button/). In its click handler, rewind the current clip and call `play()` before any asynchronous work. Handle rejection again.
3. **Cancel stale work.** Give each attempt an ID. On replay, clip change or exit, invalidate the old ID, clear its timer and [pause the old playback](https://html.spec.whatwg.org/multipage/media.html#dom-media-pause). Check the clip after a save. Check the attempt ID before delayed playback and in both promise handlers. Ignore superseded results, including an expected `AbortError` from interruption. A late handler must never pause a newer clip.

## Device checks still needed

Test desktop Chromium, Firefox, Mac Safari and Safari on a physical iPhone or iPad. Start with a fresh profile, then repeat with autoplay restricted and allowed where available. Try fast and slow saves plus the delay, slow media loading, tap and keyboard replay, and switching clips or leaving mid-request. Record browser and OS versions, promise outcomes and which clip was audible. Verify one replay per action, no stale sound or status, and uninterrupted saving.
