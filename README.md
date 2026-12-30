# Tiny VAD

Two streaming voice activity detectors in **497 bytes of Python** and **434 bytes of Python + NumPy**. They process 16 kHz mono PCM in 30 ms frames. The source is the model. The search mutates signal-processing rules and constants without neural training or backpropagation.

**[▶ Try the listening room](https://lihua919.github.io/tiny-vad-hl/?lang=en)**　·　[中文试听](https://lihua919.github.io/tiny-vad-hl/?lang=zh)　·　[Browser source](demo/README.md)

[![Animated timeline of the 0 dB chainsaw remix with reference speech, false alarms and missed speech. Open this example in the listening room.](demo/preview.gif)](https://lihua919.github.io/tiny-vad-hl/?scene=saw&snr=0)

Switch between the full recording and the intervals kept by each detector. Try [short phrases in wind](https://lihua919.github.io/tiny-vad-hl/?scene=wind), [footsteps with no speech](https://lihua919.github.io/tiny-vad-hl/?scene=steps), or [a chainsaw at five noise levels](https://lihua919.github.io/tiny-vad-hl/?scene=saw). The preview above uses a validation remix.

**Try your own recording.** Choose or drop a browser-readable file. The page processes it locally and can export the selected track as WAV or frame decisions as CSV. Silero loads on demand. Without reference labels, the player shows detected speech time and share. [How it works](demo/README.md#local-recordings)

| Detector | Source size | Runtime | History |
|---|---:|---|---:|
| [A · Python](vad_a.py) | 497 bytes | Python standard library | 14 frames |
| [B · NumPy](vad_b.py) | 434 bytes | Python + NumPy | 13 frames |

> [!WARNING]
> **v0.1.0 is an experimental pre-release.** An audit found 145 speech-labeled frames that became digital silence during PCM16 conversion in the development data. The original background false-alarm rates also include silent frames. The effect on the recorded holdout is unknown. Read the [audit and errata](ERRATA.md) before comparing results.

[Use a detector](#use-either-detector) · [Verify offline](#verify-the-experiment) · [Methods](METHODS.md) · [MIT license](LICENSE)

## Recorded holdout results

The four detectors processed **270,151 identical 30 ms frames** from 461 streams (2.25 hours). Each detector started with fresh state for each stream. All timing was recorded on Apple M4 with a single CPU inference thread. Both small detectors are causal, self-contained source files. Their scores are signed margins.

| Detector | Bytes | ROC-AUC | F1 | Background FAR | Music FAR | Environment FAR | µs/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Python | 497 | 0.9544 | 0.8678 | 3.77% | 12.27% | 1.93% | 116.01 |
| B · NumPy | 434 | 0.9612 | 0.8862 | 3.45% | 8.52% | 2.35% | 48.47 |
| WebRTC · mode 3 | 87,962 | 0.7455 | 0.7804 | 43.32% | 58.14% | 40.11% | 1.93 |
| Silero · 0.60 | 2,204,103 | 0.9890 | 0.9459 | 0.43% | 0.86% | 0.34% | 72.11 |

**B is the smaller, faster tiny detector.** It uses 63 fewer bytes than A and scores 2.39 times as many frames per second. B has higher F1 and fewer music false alarms. A has fewer false alarms on environmental recordings and runs with Python alone. Silero leads on accuracy and WebRTC on speed.

Background FAR counts false positives among 108,173 frames containing no LibriSpeech audio, including 19,229 instrumental and 88,944 environmental frames. The pooled rate weights each frame equally. Overall FAR also counts pauses in speech recordings. The reference has 132,225 speech frames and 137,926 negative frames.

WebRTC provides hard decisions, so its AUC equals balanced accuracy. Silero uses continuous 32 ms ONNX blocks mapped to each 30 ms frame midpoint. That alignment can add up to 16 ms of lookahead beyond the frame end. The table measures compute time. The payloads are Python source for A and B, the installed binding and native extension for WebRTC, and the ONNX graph including weights for Silero. Runtimes and libraries are excluded.

[Full-precision CSV](results.csv) · [Scoring definitions and data sources](METHODS.md) · [Final JSON](record/result.json)

## Use either detector

Pass one 960-byte frame of mono, signed little-endian 16-bit PCM at 16 kHz. Keep a separate initially empty list for each stream. Clear it between recordings. The function includes all coefficients and the decision threshold. Use a strictly positive score for speech.

~~~python
from vad_a import vad  # or from vad_b import vad

state = []
def is_speech(frame):
    if len(frame) != 960:
        raise ValueError("Expected 480 signed PCM16 samples")
    return bool(vad(frame, state) > 0)
~~~

A evaluates a small group of Fourier bins by polynomial recurrence, then combines changes in low-frequency energy and waveform differences. B uses a Hann-windowed real FFT, compares short and longer spectral movements, and penalizes persistent peaks. Neither requires learned parameters outside the file. Both assume a little-endian host. The 500-byte limit covers source bytes only.

## Verify the experiment

The offline check uses only Python's standard library. It checks the distribution, source hashes, receipt sequence and aggregate arithmetic without downloading audio or running any model.

~~~bash
python3 -I verify_release.py
~~~

### Reproduce the development search

Use an Apple Silicon Mac with Bash, curl, and either uv or CPython 3.11. Allow about 3 GB of free space. The first run fetches about 485 MB of public inputs and the 2.2 MB Silero baseline. Review the [data terms](METHODS.md#public-inputs) before downloading. Four concurrent transfers are allowed. Numeric work is single-threaded.

~~~bash
bash reproduce.sh --search --check-only --run .run/development
.venv/bin/python -I verify_release.py --development .run/development
~~~

The second command compares the regenerated split, audio and label digests, search traces and detector files. It also reports the all-zero development frames described in the [errata](ERRATA.md). The download-only command is `bash download.sh` and requires a `python3` executable. The default cache is `.cache/`.

### Optional full reproduction

> [!IMPORTANT]
> The command below performs a **new holdout evaluation** in a separate directory. Use it only for a deliberate independent replay of this fixed experiment. It leaves the published `record/` directory untouched.

~~~bash
bash reproduce.sh --search --run .run/replay
~~~

Omit `--search` to score the frozen sources directly. The original script prints metric differences. For a strict comparison of an existing replay's data, score hashes and metrics, use `python3 -I verify_release.py --replay .run/replay`. Timing varies by machine and is excluded from this comparison.

Each directory accepts one final pass. Later invocations with a completed directory read its saved results, even with `--check-only`. The marker cannot prevent someone from starting a separate run elsewhere. Keep development and replay directories distinct.

## Error counts

| Detector | TP | FN | FP | TN | Recall | Precision | Overall FAR | Background FP | Music FP | Environment FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Python | 109,008 | 23,217 | 9,987 | 127,939 | 82.44% | 91.61% | 7.24% | 4,080 | 2,359 | 1,721 |
| B · NumPy | 112,035 | 20,190 | 8,594 | 129,332 | 84.73% | 92.88% | 6.23% | 3,729 | 1,639 | 2,090 |
| WebRTC · mode 3 | 124,087 | 8,138 | 61,704 | 76,222 | 93.85% | 66.79% | 44.74% | 46,857 | 11,179 | 35,678 |
| Silero · 0.60 | 121,665 | 10,560 | 3,362 | 134,564 | 92.01% | 97.31% | 2.44% | 467 | 165 | 302 |

At the default 0.50 threshold, the same Silero scores give F1 0.9507 and background FAR 0.65%. The primary table uses the validation-selected operating point.

## SNR breakdown

![F1 and background false-alarm rates at five SNRs](by-snr.svg)

The right panel uses a logarithmic scale to show the smaller false-alarm rates. Each SNR row covers mixed streams, including their gaps. Standalone background streams have no SNR and count toward the main table only. Each cell below gives F1 / background FAR.

| SNR | A | B | WebRTC | Silero |
|---|---:|---:|---:|---:|
| 0 dB | 0.7828 / 10.19% | 0.8235 / 10.90% | 0.7654 / 68.14% | 0.8975 / 1.22% |
| 5 dB | 0.8639 / 5.32% | 0.8793 / 4.93% | 0.8011 / 57.17% | 0.9469 / 0.83% |
| 10 dB | 0.8960 / 2.25% | 0.9120 / 1.11% | 0.8225 / 41.51% | 0.9580 / 0.49% |
| 15 dB | 0.9150 / 0.35% | 0.9252 / 0.33% | 0.8611 / 29.08% | 0.9659 / 0.11% |
| 20 dB | 0.9193 / 0.14% | 0.9258 / 0.06% | 0.9107 / 14.59% | 0.9680 / 0.15% |

## Development evidence

The original search used train for program mutations and validation for selection and thresholds. A seven-frame maximum of absolute waveform level served as the simple development reference. The original holdout scores were recorded after the source and configuration freeze.

| Validation method | AUC | F1 | Background FAR | Training proposals |
|---|---:|---:|---:|---:|
| Level only | 0.8596 | 0.7846 | 23.35% | — |
| A | 0.9656 | 0.9067 | 3.72% | 1,386 |
| B | 0.9722 | 0.9172 | 3.07% | 4,242 |

The submitted programs matched all accelerated train and validation decisions over 844,774 frames per model. Search effort counts attempted proposals. The selection rule prefers shorter programs within 0.001 of the best validation utility. The bounded search does not establish global minimality.

Before scoring the final streams, a [fresh Python 3.11.14 environment](record/reproduction.json) rebuilt the manifest, training and validation digests, both search traces and both source files byte for byte using the verified download cache. The original environment ran Python 3.11.9. The rehearsal stopped at the development checks.

Music was reserved in full. The test uses synthetic mixes of real recordings, and word boundaries are forced alignments. Repeated clips and adjacent frames are correlated. See [the protocol](METHODS.md) for the scope of these results, noncommercial ESC-50 terms and attribution.

## Exact sources and integrity

The source blocks below include the final LF. The complete evidence is in [record/](record/).

### Variant A · [vad_a.py](vad_a.py) · 497 bytes

SHA-256 `63ebbfe78f5b283b71eaa47fbe407f102e3f32c1b3dc40a8bde46d3e66d5040b`

~~~python
from math import*
def vad(x,s):
 x=memoryview(x).cast('h')
 y=[sum(x[j:j+5])*j*(480-j)for j in range(0,480,5)]
 v=[]
 for i in range(4,22):
  z,t=(-1)**(i/48),0
  for j in y:t=t*z+j
  v+=log(6e7+abs(t)),
 m=sum(v)/18
 D=lambda x:[i-j for i,j in zip(x,x[1:])]
 A=lambda x:sum(map(abs,x))
 d=D(x)
 h,p=[log(5e3+A(z))for z in(d,D(d))]
 s[:]=s[-13:]+[(3*m-h,m-p,h-p,*[a-m for a in v])]
 a,b,c,*t=zip(*s)
 R=lambda v:max(v)-min(v)
 return max(a[-4:])/2+R(b)+R(c)+sum(R(v)/3-A(D(v))/34 for v in t)-36.9
~~~

### Variant B · [vad_b.py](vad_b.py) · 434 bytes

SHA-256 `0a62662590700bb869ac5171dd1edf515aab30a85d9469ac4afee22f72ca0470`

~~~python
from numpy import*
w=hanning(480)
def vad(x,s):
 x=log(380+abs(fft.rfft(frombuffer(x,'h')*w)))
 y=x[3:25]
 j=x[20:95]
 r=r_[x[5:18].mean(),y.mean(),x[155:230].mean(),abs(diff(y)).mean(),y,exp(j-j.max())]
 s[:]=(s or[r]*12)[-12:]+[r]
 a=array(s).T
 p,m,h,g=a[:4]
 v=a[4:26]-m
 return max(p[-4:])+ptp(m-h)+2.5*ptp(g)+2*g.mean()+6*abs(v[:,3:]-v[:,:-3]).mean()-3*abs(diff(v)).mean()-2.5*a[4:26].std(1).mean()-13*a[26:].mean(1).std()-13.4
~~~

| Receipt | SHA-256 |
|---|---|
| [Split manifest](record/manifest.json) | `df8b04f062289a02c0a9ca9a6c987c9f34a85a4cc4ca4db22fa08a8d1c0b2325` |
| [Freeze](record/freeze.json) | `d341787df6bb9badeb3ca4ac5046aa8cf76661e66e30cd7cd61363415d559a95` |
| [Holdout aggregate](record/result.json) | `2132f06e825906fe61dc9bc22219fcd3a0053a3ec804ed6a1af37b6995deab12` |

## License

[MIT](LICENSE) covers the original source code and associated documentation. Datasets, alignments, dependencies and baseline models retain their own terms. The [v0.1.0 benchmark archive](https://github.com/LIHUA919/tiny-vad-hl/releases/tag/v0.1.0) contains no audio or pretrained model. The current branch includes [credited demonstration clips](demo/audio/README.md). ESC-50 and several music tracks carry noncommercial restrictions. See [public inputs and attribution](METHODS.md#public-inputs).
