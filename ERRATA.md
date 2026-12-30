# v0.1.0 · Development audit and known limitations

The first release preserves the original experiment, including its data-generation defect. The detector files, scoring code, inputs index, split manifest, thresholds and [original measurements](record/result.json) remain byte-identical to the recorded run. The checks below used development data and published aggregates. The audit did not replay the holdout.

## Some speech frames became digital silence

The [mixer](corpus.py#L257-L272) scales speech according to background RMS during the aligned words. It checks the requested SNR in floating point, then applies a common gain and rounds the mix to PCM16. When noise is very quiet during the words, a numerically valid SNR can still push the speech below the resolution of 16-bit samples.

An independent reconstruction from the original recordings identified six affected mixed streams out of 1,042 across train and validation. The corresponding clean speech frames contained a signal. Most of the losses arose when the local background was just above the mixer's fallback threshold. Peak limiting contributed to three of the lost frames. In the most affected validation stream, 42 of 49 speech frames were silent after mixing despite a target of 20 dB.

| Partition | All-zero frames labeled speech | All-zero frames in background-only intervals |
|---|---:|---:|
| Train | 100 / 260,188 | 20,003 / 238,237 |
| Validation | 45 / 132,380 | 10,227 / 123,076 |

These counts require every one of the 480 PCM samples in a frame to equal zero. Omitting only the 45 all-zero positive frames from validation statistics raises A's F1 by 0.000155 and B's by 0.000158. That calculation cannot predict the impact of repairing and remixing the entire stream.

## Background FAR depends on what is counted

The original background-only denominator includes silent gaps in the background recordings. To measure sensitivity, the audit kept the same validation inputs, thresholds and streaming state, then excluded digitally silent background frames from the tally only.

| Detector | All background frames (123,076) | Nonzero background frames (112,849) |
|---|---:|---:|
| A | 3.72% | 4.06% |
| B | 3.07% | 3.34% |
| WebRTC mode 3 | 40.33% | 43.98% |
| Silero at 0.60 | 0.71% | 0.77% |

These are **validation** results. The impact on the historical holdout is unknown. No holdout numbers were replaced or adjusted. A corrected benchmark needs a separately versioned mixer, checks on the quantized signal, and a fresh evaluation set.

## What was verified

- The source files are 497 and 434 bytes including the final LF. An independent audit ran the detectors on all 844,774 development frames, rebuilt the baseline adapters and matched the recorded development confusion counts.
- No overlap was found across partitions in speakers, utterances, chapters, noise categories or background source IDs. Some books recur in different chapters. The data loader parses an alignment archive shared by all partitions before filtering. Only the selected development recordings were decoded into development streams.
- Independent development runs regenerated the two source files and search traces byte for byte. The trace files describe the final recorded search. Earlier exploratory trials have no immutable log.
- The original holdout record contains aggregate counts and digests. They allow checks of F1, false-alarm rates, recorded timing arithmetic and the receipt sequence. Continuous-score AUC and live timing cannot be independently remeasured from the aggregates alone.

## Running the checks safely

[Offline verification](verify_release.py) reads only distributed files by default. Use the [development commands](README.md#verify-the-experiment) to confirm the all-zero counts locally. This helper was added for publication and sits outside the original freeze.

The frozen wrapper only protects a single run directory. If that directory already has a final marker, it will verify saved aggregates and return before considering `--search` or `--check-only`. Use a dedicated development directory. On a new run, `--check-only` stops before the original final-stage comparison of development hashes. The separate verifier compares the regenerated data and search outputs. Full replays print metric differences. The verifier's optional `--replay` mode fails on score-hash or metric drift, even if it results from platform differences.

For fair comparisons, keep in mind that the WebRTC AUC uses hard decisions and Silero's 32 ms window can require up to 16 ms beyond a 30 ms frame boundary. The latency table reports compute cost per frame.
