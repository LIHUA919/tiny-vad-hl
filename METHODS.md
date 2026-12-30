# Benchmark protocol

This describes the frozen v0.1.0 experiment. Read the [development audit and known limitations](ERRATA.md) alongside the results.

## What this measures

The task is frame-level voice activity in synthetic mixes of real audiobook recordings and real background recordings. A positive is an aligned spoken word, including unvoiced consonants covered by that word. The benchmark tests generalization to new speakers and noise categories. Its results do not establish accuracy for meetings, live microphones, competing voices or other languages.

[The split manifest](record/manifest.json) was SHA-256 locked before policy development. Its digest is `df8b04f062289a02c0a9ca9a6c987c9f34a85a4cc4ca4db22fa08a8d1c0b2325`. The manifest contains the scoring rules, exact stream recipes, input index digest and renderer digest. [The split receipt](record/split-lock.json), [selection](record/selection.json), [development audit](record/validation.json), [freeze](record/freeze.json), [exclusive start marker](record/holdout.started) and [aggregate result](record/result.json) establish the recorded sequence. The hashes detect changes. They are local receipts, without an external timestamping authority.

## Public inputs

The dataset download totals 485,255,709 bytes. The pinned CPU baseline adds 2,204,103 bytes. [The source index](sources.sha256) covers all 335 files. The v0.1.0 archive contains scripts and receipts. The benchmark fetches audio and the Silero model directly from their respective providers. The separate [listening room](demo/README.md) uses [three credited validation excerpts](demo/audio/README.md) and supplemental listening remixes. No demo outputs enter the recorded results.

| Source | Role | Terms and attribution |
|---|---|---|
| [OpenSLR 12, LibriSpeech dev-clean](https://www.openslr.org/12) | English speech, mono 16 kHz FLAC | Panayotov, Chen, Povey and Khudanpur. CC BY 4.0. The archive includes the recording credits. |
| [Tom Brenner, LibriSpeech alignments v1.0.0](https://github.com/Tom-Brenner/librispeech-vctk-phone-alignments/releases/tag/v1.0.0) | Independent word boundaries from the Montreal Forced Aligner | The [project description](https://github.com/Tom-Brenner/librispeech-vctk-phone-alignments) documents the alignment process. We found no explicit reuse license on the alignment release page. Check the publisher’s terms for your use. |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | Nine 5-second field recordings in each of 36 environmental categories | K. J. Piczak. The full collection is CC BY-NC 3.0. See [recording credits and terms](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) before reuse. |
| [librosa example audio](https://github.com/librosa/data/tree/main/audio) | Seven instrumental tracks, all held out together | See the [track index](https://github.com/librosa/librosa/blob/main/librosa/util/example_data/index.json), individual track metadata and [upstream checksums](https://github.com/librosa/librosa/blob/main/librosa/util/example_data/registry.txt). |

Music selections are Sweet Waltz by Setuniman, Pistachio Ice Cream Ragtime by The Piano Lady, [Hungarian Dance No. 5](https://raw.githubusercontent.com/librosa/data/main/audio/Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_%28string_orchestra%29.txt) by Brahms, performed by US Army Strings, Dance of the Sugar Plum Fairy and Vibe Ace as performed or arranged by Kevin MacLeod, Choice by Admiral Bob featuring Snowflake (drum and bass excerpt edited by Brian McFee), and the solo trumpet loop by Mihai Sorohan. These recordings test instrumental backgrounds. No claim is made about songs with vocals.

The [Sweet Waltz](https://raw.githubusercontent.com/librosa/data/main/audio/147793__setuniman__sweet-waltz-0i-22mi.txt) and [Pistachio](https://raw.githubusercontent.com/librosa/data/main/audio/442789__lena-orsa__happy-music-pistachio-ice-cream-ragtime.txt) credits state CC BY-NC 3.0. The [Choice credits](https://raw.githubusercontent.com/librosa/data/main/audio/admiralbob77_-_Choice_-_Drum-bass.txt) specify noncommercial use, naming 3.0 in the text and linking to 4.0. Check the upstream terms before reuse. This repository's [MIT license](LICENSE) applies to its original code and documentation.

## Partition and labels

| Partition | Unique speakers | ESC-50 categories | Music categories | Use |
|---|---:|---:|---:|---|
| Train | 20 | 18 | 0 | Structural search and coefficient refinement |
| Validation | 10 | 9 | 0 | Choose programs, decision thresholds and baseline modes |
| Holdout | 10 | 9 | 1 | One common final evaluation |

* Split the 40 speakers by the sex field in the published metadata, with equal counts per sex in each partition. The speaker used to verify the alignment schema belongs to training. Within each of nine predefined four-category ESC groups, assign two categories to train and one each to validation and holdout using a deterministic hash order.
* Check that speaker IDs, utterance IDs, category names, filenames and source recording IDs do not overlap. ESC excerpts come from distinct Freesound source IDs. A category can recur within its partition. The whole music category receives twice the scheduling weight of one ESC category in the final partition.
* The manifest builder uses the catalog and checks alignment availability. The loader parses the shared alignment JSON, including entries for other partitions, then filters by requested utterance ID. Development loads decode audio and generate frame labels for train and validation only. The downloader verifies all file checksums. The final audio renderer starts after the freeze and the per-directory exclusive marker.
* At 16 kHz each 30 ms frame contains 480 samples. Include a frame if it is complete. Label it positive when the midpoint is in a nonempty aligned word interval, with start included and end excluded. There is no ignored boundary collar. Discard the incomplete tail of each utterance. Speech timestamps are automatic alignments and can be imperfect at boundaries. Neither baseline generates labels.

## Mixing

1. Decode to mono. Resample backgrounds to 16 kHz with polyphase filtering, remove the mean and normalize RMS. Shuffle a category's recordings, start at a deterministic offset and crossfade successive items over 100 ms. A background bed can reuse recordings within a partition.
2. Each mixed stream has one to three utterances from one speaker. Use random leading and trailing gaps from zero to 140 frames and internal gaps from 12 to 140 frames. Include approximately one standalone background stream per two mixed streams, each 160 to 360 frames long. No detector receives an offset, speaker ID, SNR, category or label.
3. Balance shuffled blocks of category and SNR assignments at 0, 5, 10, 15 and 20 dB. Normalize each utterance by its RMS over active frames. Scale clean speech relative to the background measured on the same active frames. The target is checked before quantization. This leaves a [known risk of losing low-level speech](ERRATA.md#some-speech-frames-became-digital-silence). The nominal background level is a random integer in −33 to −21 dBFS minus the SNR draw. A common gain caps scene peaks at 98% of full scale. Standalone scenes use the same level draw and have no SNR label.
4. Quantize the final stream once to signed, little-endian 16-bit PCM. All four detectors receive the same ordered 960-byte frames. Reset the detector at each independent stream boundary and retain state inside the stream.

## Heuristic learning

[programs.py](programs.py) contains two source-code grammars and equivalent vectorized development calculations. [learn.py](learn.py) enumerates candidate structures and mutates constants without gradients. The programs are the models. All parameters and history updates live in their source. The optimizer, NumPy-based search accelerators and benchmark never have to ship with variant A. Codex designed the candidate programs and mutation rules. Python executes the discrete search. Silero runs only as a neural baseline and does not supply training targets or candidate scores.

The initial probes compared level, zero crossings, lagged differences, autocorrelation, simple filter banks, spectral peaks and spectral motion. Changes in spectral balance and repeated movement across low-frequency bins were useful on development data. The reproducible search narrows these hypotheses by changing the pooling factor, spectral bands, temporal window, floor, taper, lag and arithmetic coefficients.

1. Evaluate proposed code on the first 192 deterministically shuffled training streams. A histogram with 0.025-unit bins approximates rank and cutoff utility cheaply. Retain improving discrete mutations subject to the byte budget. Combine promising structural changes and refine finalists on the entire training partition.
2. Calibrate a scalar threshold on validation in 0.1 steps. Score the actual ROC-AUC with mid-ranks for ties. Test shorter candidates by removing terms. The predeclared selection utility is **0.40 × ROC-AUC + 0.40 × F1 + 0.20 × (1 − background-only FAR)**. Among validation candidates within 0.001 of the maximum, choose the smallest, then the better utility. This is a bounded search with no proof of global minimality.
3. Check direct execution against the accelerated calculations on every training and validation frame. The gate requires identical decisions and maximum absolute score error below 0.000002. A regression case changes one sample by one PCM unit to check that very small spectral changes survive the acceleration.
4. Freeze both source hashes, the selected reference settings, dependencies and relevant scripts. The scoring command refuses an existing start marker. The original final pass generates only aggregate metrics, digests and timings. The saved hashes and chronological checks support verification without another inference run.

The [A search trace](record/search_a.json) and [B search trace](record/search_b.json) give initial parameters, accepted moves, proposal counts, validation source strings, ablations and winning hashes. Counts include attempted mutations, including repeated or oversized programs. They measure search effort.

## Baselines and metrics

* [WebRTC VAD wheels 2.0.14](https://pypi.org/project/webrtcvad-wheels/2.0.14/) evaluates the native 16 kHz, 30 ms API. Validation selects one of modes 0–3. The API returns a hard boolean. Its tie-correct ROC-AUC is exactly (recall + specificity) / 2, the balanced accuracy at that one operating point. The other systems supply continuous scores.
* [Silero VAD v6.3](https://github.com/snakers4/silero-vad/releases/tag/v6.3) runs the upstream ONNX graph with the [streaming state convention](https://github.com/snakers4/silero-vad/blob/v6.3/src/silero_vad/utils_vad.py). Feed contiguous 512-sample blocks with 64 samples of left context. Zero-pad only the last partial block. Select the block containing the 30 ms frame midpoint, which maximizes overlap. This mapping can require up to 16 ms of future audio relative to a 30 ms frame end. This is an offline alignment to the common scoring grid. Tune the probability threshold on validation from 0.01 to 0.99. Also compute the 0.50 operating point from the same final scores.
* Pool all frames for ROC-AUC, F1, precision, recall and overall FAR. AUC gives half credit for ties. F1 is 2TP / (2TP + FP + FN). Overall FAR is FP / (FP + TN), including pauses in speech recordings. **Background-only FAR** is the fraction of explicitly speech-free frames flagged as speech. This includes inserted gaps and standalone backgrounds. Music and environmental rates use their respective subsets of those frames. All false-alarm rates are percentages of frames.
* Timing uses a warmed, serial, single-threaded loop on CPU. The timer includes inference, per-frame input conversion, state updates and Silero remapping. It excludes reading audio, preparing the common PCM frames, model loading, per-stream state creation and scoring. Rotate execution order per stream. Divide accumulated wall-clock nanoseconds by 1,000 times the number of common 30 ms frames. This is average compute time, separate from the audio window duration and alignment lookahead. macOS can move the thread among cores. System load and thermal conditions affect timings.
* Bytes count exact source files, including final line feeds, for A and B. WebRTC uses the installed Python binding plus native extension. Silero uses its ONNX graph with weights. General-purpose runtimes, libraries, harness adapters and working memory are excluded. The three types of payload have different packaging costs.

## Interpretation limits

The test represents mixtures with repeated noise recordings and time-correlated frames. Frame counts are not independent sample counts. The splits separate speaker IDs and background categories. This does not imply independence of every book, scene or frame. Upstream model pretraining data cannot be independently audited here. Results apply to the described dataset, gains, SNR grid and reference labels.
