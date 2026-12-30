# Listening room

[Open the player](https://lihua919.github.io/tiny-vad-hl/) · [中文试听](https://lihua919.github.io/tiny-vad-hl/?lang=zh)

## What you hear

The selected track keeps detected frames in place and mutes everything else. A 3 ms fade at each gate edge reduces clicks. Speech and any background inside those frames remain mixed. WAV export follows the current selection and preserves the original timeline. CSV export includes every detector available for the current file, with start and exclusive end times in milliseconds.

The built-in recordings are **validation** examples. Reference speech uses the original word alignment. Green indicates speech correctly detected, orange hatching marks false alarms and red hatching marks missed speech. These counts include word gaps and are displayed in seconds. They are different from the benchmark's background-only false-alarm percentage. See [known limitations](../ERRATA.md).

| Scene | Source stream | What to listen for |
|---|---|---|
| Short phrases | Validation #209 · 4.80 s · wind, 15 dB | A short pause and two phrase onsets |
| Footsteps | Validation #69 · 5.43 s · no speech | Any detected interval is a false alarm |
| Chainsaw | Validation #163 · 9.90 s · 20 dB | Compare the same reading at 15, 10, 5 or 0 dB, or the background alone |

The original clips match the corresponding PCM in the frozen validation cache. The extra chainsaw settings are listening experiments. They were created by adding a scaled, quantized copy of the same background to the 20 dB mix. The player reconstructs those variants with the gains in [scenes.json](audio/scenes.json). All eight sets of decisions come from the frozen Python programs, WebRTC mode 3 and the Silero v6.3 ONNX model at threshold 0.60. The synthetic remixes do not contribute to any published benchmark score.

## Local recordings

Choose or drop one audio file supported by your browser. PCM WAV and MP3 are useful starting points. Limits are 64 MiB, 10 minutes and at least one full frame. Web Audio decodes at 16 kHz, averages channels, converts to signed PCM16 and discards any incomplete final 30 ms frame. Different browser decoders may produce slightly different samples.

The browser runs A and B as JavaScript ports, plus a WebAssembly build of the same WebRTC code as the Python binding. Selecting Silero loads the ONNX model and CPU WebAssembly runtime on demand, about 13.5 MB. No microphone permission, server inference or account is needed. No network request carries the file, filename or scores. The host serves ordinary static assets and may log requests for those assets. Personal recordings have no reference labels, so only time and share detected as speech are displayed. Use **Clear file** to return to a bundled example.

Click a track label to switch the listening selection. Click or drag across the timeline to seek. With the timeline focused, use the arrow keys to step one frame or Shift + arrow to jump one second. The space bar toggles playback when no other control has focus.

## Build and test

Use Python 3.11 and curl from the repository root. The builder fetches checksum-pinned dependencies and assembles a static tree. It never reads a benchmark partition. All resources used at runtime come from the same origin.

~~~bash
python3 tools/build_site.py
python3 -m http.server 8080 --bind 127.0.0.1 --directory .site-build
~~~

Open [localhost](http://127.0.0.1:8080/). GitHub Pages serves the assembled tree from the root of the gh-pages branch. The main branch stores the site source and small fixtures. The optional ONNX Runtime and Silero payloads are added to the deployment tree by the builder.

Run the parity checks with a recent Node.js version (tested on Node 26). The first command checks all 2,321 demo frames for A, B and WebRTC, including PCM hashes, gating and WAV round trips. The second also runs Silero and requires the assembled site.

~~~bash
node tools/test_demo.mjs
node tools/test_demo.mjs --silero
~~~

To recreate the recordings from an existing verified development cache, use the benchmark environment. The generator checks the frozen source and validation hashes and consumes only validation inputs.

~~~bash
.venv/bin/python -B tools/demo_clips.py .run/development .cache
~~~

The bundled WebRTC module can optionally be rebuilt with Python 3.11, curl, clang with wasm32 support, and wasm-ld or the Rust toolchain's rust-lld.

~~~bash
python3 tools/build_webrtc.py
~~~

## Attribution

See [recording credits and licenses](audio/README.md). The player code is [MIT](../LICENSE). The third-party recordings, algorithms and runtimes have their own terms.

- [WebRTC VAD](https://pypi.org/project/webrtcvad-wheels/2.0.14/) from the 2.0.14 source distribution, compiled for one 16 kHz mode-3 stream. [Redistribution notice](vendor/WebRTC-LICENSE.txt).
- [Silero VAD v6.3](https://github.com/snakers4/silero-vad/blob/v6.3/LICENSE) and [ONNX Runtime Web 1.22.0](https://github.com/microsoft/onnxruntime/blob/v1.22.0/LICENSE) use their upstream licenses. The published player links the license copies and ONNX Runtime third-party notices in its credits.
