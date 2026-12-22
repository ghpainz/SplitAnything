# SplitAnything

A Windows app that splits the vocals of acapellas and normal songs into up to six parts (bass, baritone,
tenor, alto, mezzo, soprano) and lists the chords and chord progressions. Everything runs on your own
computer; your audio is never sent anywhere.

## Install

1. Download `SplitAnything-Setup.exe` from [Releases](../../releases) and open it.
2. Click **Install**. Setup detects an NVIDIA card by itself and otherwise installs the processor version.
3. With your first split, the app downloads the AI models once (3 GB).

The installer is not digitally signed. If Windows SmartScreen shows a warning, choose
**More info → Run anyway**, or run the app from source as described below.

| | Minimum | Recommended |
| --- | --- | --- |
| System | Windows 10/11, 64-bit | |
| Graphics card | Not required (much slower on the processor) | NVIDIA with 6 GB or more |
| Memory | 8 GB | 16 GB |
| Free disk space | 12 GB | |

## What it does

- **Input:** MP3, WAV, FLAC and MPEG (`.mpeg`, `.mpg`, `.mpga`, `.mp2`; for video, the audio track is used). Mono or stereo.
- **Output:** WAV (32-bit float), FLAC (24-bit) or MP3 (320 kbps). WAV and FLAC use no lossy compression.
- **Instrumental:** the music becomes its own track, and the vocals are still split from each other.
- **Octaves and parallel fifths:** overlapping harmonics are split by following the notes. If the spectrum
  is too blended, an octave is deliberately left together, and the result screen shows where that happened.
- **Chords:** a timeline, the key, Roman numerals and repeating progressions.

### How it protects the sound

The split voices are not regenerated. For every moment and frequency, the app works out how much of the
recording belongs to each voice and shares the recording out in those proportions. Adding all the
voices together gives back the original recording, so nothing is lost in the split.

## How well it splits

Measured on real choir recordings (Choral Singing Dataset, singers not used in training), as 30-second
mono mixes. Higher SI-SDR means a cleaner split. The number of voices was set by hand.

| Mix | Before | After |
| --- | --- | --- |
| 2 voices, parallel fifths | -0.1 dB | 9.2 dB |
| 2 voices, parallel octaves | -0.1 dB | 5.2 dB |
| 3 voices | -3.3 dB | 5.3 dB |
| 4 voices (average of two quartets) | -4.8 dB | 4.0 dB |
| 6 voices | -7.3 dB | -2.0 dB |
| 4 voices, one doubling the bass an octave up | -4.8 dB | -4.1 dB |

With two to four voices the parts separate clearly, but you may faintly hear the others behind them.
**With six voices there is much more bleed, especially in bass and baritone.** Results improve when the
singers are spread across the stereo image. On the same recordings about 86% of chord roots and 73% of full
chords were right. The chord settings were also tuned on those recordings, so expect less on other music.

## Run from source

Requires Python 3.14.

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m splitanything
```

Without an NVIDIA card, replace `cu130` in the address with `cpu`. Models and split songs are stored in
`%USERPROFILE%\SplitAnything-runtime`; set the `SPLITANYTHING_HOME` environment variable to use another folder.

Tests: `pip install pytest httpx`, then `python -m pytest`.
Installer: `powershell -ExecutionPolicy Bypass -File installer\build.ps1`.
Pushing a tag such as `v1.0.0` makes GitHub Actions build the installer and attach it to a release.

## License

The app's code is under the [MIT](LICENSE) license. **The part models are under CC BY-NC 4.0, so you may not
use the app with them commercially.** The models are not included in this repository; they are downloaded
from their authors' pages. Sources and credits: [THIRD_PARTY.md](THIRD_PARTY.md).
