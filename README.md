# split_audiobook

Transcribe an audiobook MP3 with Whisper, find the chapter and section announcements ("Chapter Twelve", "Part Two", "Prologue", …), and split the MP3 at those points with ffmpeg.

It is built to run long audiobooks on a modest GPU (tested on 8 GB) without running out of GPU memory or RAM.

## Files

| File | Purpose |
|---|---|
| `split_audiobook.py` | The script |
| `environment.yml` | Conda environment that runs it (Python 3.11, ffmpeg, faster-whisper, CUDA 12 cuBLAS) |

## How it works

1. **Find pauses.** ffmpeg's `silencedetect` filter streams through the whole file once and records every pause.
2. **Transcribe in chunks.** The audio is decoded about 15 minutes at a time, straight into memory, and transcribed with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Chunk boundaries are placed inside pauses, so no word is cut in half.
3. **Detect headings.** Transcript segments that *begin* with a heading are kept: numbered headings (`Chapter`, `Part`, `Book`, `Section`, `Volume`, `Act` followed by a number, numeral or number word) and stand-alone ones (`Prologue`, `Epilogue`, `Introduction`, `Preface`, `Foreword`, `Interlude`, `Afterword`, `Acknowledgments`, `Appendix`, `Author's Note`, `Opening/End Credits`). Each cut is moved into the pause just before the narrator speaks the heading.
4. **Split.** Each piece is cut with ffmpeg stream copy (`-c copy`): no decoding or re-encoding. Each file gets title and track-number tags.

### Memory use

- The full audio is never held in memory: one chunk (~58 MB) at a time.
- Whisper runs with `int8_float16` weights: `medium.en` needs roughly 2 GB of GPU memory, `large-v3` about 3–4 GB.
- Splitting uses no GPU and almost no RAM.
- Every stage is saved to disk, so an interrupted run resumes where it stopped.

## Installation

Requires an NVIDIA driver that supports CUDA 12 (driver 525 or newer). A separate CUDA toolkit install is **not** needed.

```bash
conda env create -f environment.yml
conda activate audiobook-split
```

The environment installs:

| Package | Version | Source |
|---|---|---|
| Python | 3.11 | conda-forge |
| ffmpeg (provides `ffmpeg` and `ffprobe`) | latest | conda-forge |
| numpy | latest | conda-forge |
| faster-whisper | 1.2.1 | pip |
| ctranslate2 | 4.9.4 (CUDA 12 build, pinned) | pip |
| nvidia-cublas-cu12 | 12.x | pip |

ctranslate2 4.9.4 needs cuBLAS 12 only (no cuDNN). The script loads cuBLAS from the `nvidia-cublas-cu12` package itself, so `LD_LIBRARY_PATH` (Linux) or `PATH` (Windows) does not need editing.

The first run downloads the Whisper model from Hugging Face (`medium.en` is about 1.5 GB) and caches it.

## Usage

The recommended workflow is a dry run, a quick review, then the split:

```bash
python split_audiobook.py book.mp3 --dry-run     # transcribe + detect, write breaks.csv
#   review book_split/breaks.csv (see below)
python split_audiobook.py book.mp3 --use-breaks  # split using breaks.csv
```

Or do everything in one go:

```bash
python split_audiobook.py book.mp3
```

Alternatively, you can listen to the book yourself and create your own `breaks.csv` file (see included example; this is great if you don't have access to a GPU), and then run:
```bash
python split_audiobook.py book.mp3 --use-breaks  # split using breaks.csv
```
If using the manual approach, the two most important fields in `breaks.csv` are the `time` and `label` fields. `time` is used for splitting the audio, and `label` is used for file naming.

### Reviewing `breaks.csv`

| Column | Meaning |
|---|---|
| `time` | Cut point in seconds (used when splitting) |
| `hms` | Same time as `hh:mm:ss.ms`; used if `time` is left blank |
| `label` | Name of the piece (becomes the file name and title tag) |
| `kind` | `heading`, `pause` (unannounced section) or `start` |
| `pause_s` | Length of the pause at the cut |
| `check` | `no clear pause before heading`: worth checking by ear |
| `text` | The transcript line that triggered the break |

You can delete rows (false hits), change labels, or add rows for breaks it missed. For a new row, filling in only `hms` and `label` is enough. Find the times in `book_split/transcript.txt`. Then run with `--use-breaks`; transcription is not repeated.

### Output

Everything goes in `<book name>_split/` (or `--out-dir`):

```
book_split/
├── 01 - Opening Credits.mp3
├── 02 - Chapter One.mp3
├── 03 - Part Two - Chapter 2.mp3
├── ...
├── breaks.csv          cut points and labels (editable)
├── transcript.txt      [hh:mm:ss] transcript for checking
├── transcript.jsonl    raw Whisper segments (resume cache)
└── silences.json       detected pauses (cache)
```

A heading that directly follows another (for example "Part Two" then "Chapter 2") is merged into one piece. Anything before the first heading becomes `Opening`.

To start over from scratch, delete the output folder. To redo only detection (for example with different options), delete `breaks.csv` and run again: the saved transcript and pauses are reused.

## Options

**Whisper**

| Option | Default | Notes |
|---|---|---|
| `--model` | `medium.en` | `small.en` (faster), `large-v3` or `distil-large-v3` (more accurate) |
| `--device` | `cuda` | `cpu` works anywhere but is much slower |
| `--compute-type` | `int8_float16` | `float16` uses more GPU memory; use `int8` with `--device cpu` |
| `--language` | `en` | |
| `--beam-size` | `5` | Lower is faster |
| `--chunk-minutes` | `15` | Audio decoded per step; lower uses less RAM |

**Detection**

| Option | Default | Notes |
|---|---|---|
| `--silence-db` | `-35` | Pause threshold. Use `-30` for noisy recordings, `-40` for very quiet ones |
| `--silence-min` | `0.5` | Shortest pause (s) that counts |
| `--min-heading-pause` | `1.0` | Headings with a shorter pause before them are flagged in `breaks.csv` |
| `--section-pause` | off | Also split at any pause at least this long (s), for unannounced scene breaks. Try 3–5 |
| `--min-length` | `60` | Shortest piece (s); closer breaks are merged |
| `--extra-heading-regex` | none | Extra headings this book uses, e.g. `'^\W*(day\|track) \d+'` |

**Workflow**

| Option | Notes |
|---|---|
| `--out-dir` | Output folder (default `<book name>_split`) |
| `--dry-run` | Stop after writing `breaks.csv` |
| `--use-breaks` | Split using the existing `breaks.csv` |
| `--reencode` | Re-encode instead of stream copy: sample-exact cuts, slower. Stream copy is accurate to ~26 ms (one MP3 frame) |

## Troubleshooting

- **Too few pauses found / cuts land mid-sentence:** raise `--silence-db` to `-30`.
- **Chapter titles misheard:** try `--model large-v3`.
- **Missed or extra breaks:** edit `breaks.csv` and re-run with `--use-breaks`.
- **Out of GPU memory:** use a smaller model (`small.en`) or keep `--compute-type int8_float16`.
- **`libcublas.so.12` / `cublas64_12.dll` not found:** make sure the `audiobook-split` environment is active and `nvidia-cublas-cu12` is installed (`pip show nvidia-cublas-cu12`).

## Tested system

Confirmed working with:

```bash
conda env create -f environment.yml
conda activate audiobook-split
python split_audiobook.py book.mp3 --dry-run
python split_audiobook.py book.mp3 --use-breaks
```

| Component | Version |
|---|---|
| GPU | _TODO: from `nvidia-smi`_ |
| GPU memory | 8 GB |
| NVIDIA driver | _TODO: from `nvidia-smi`_ |
| CUDA version (driver) | _TODO: from `nvidia-smi`_ |
| Python | 3.11 |
| faster-whisper | 1.2.1 |
| ctranslate2 | 4.9.4 |
| nvidia-cublas-cu12 | 12.x |

<!-- Paste the full `nvidia-smi` output below if wanted:

```
nvidia-smi output here
```
--> 
