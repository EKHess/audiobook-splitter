#!/usr/bin/env python3
"""
split_audiobook.py — transcribe an audiobook MP3 with Whisper, find chapter /
section announcements, and split the MP3 at those points with ffmpeg.

Memory design (why this won't blow up an 8 GB GPU or your RAM):
  * The audio is NEVER loaded whole. ffmpeg decodes one chunk at a time
    (default ~15 min = ~58 MB of 16 kHz float32) straight into a numpy array,
    which is transcribed and then discarded.
  * Chunk boundaries are placed inside detected silences, so no word is cut.
  * Whisper runs through faster-whisper (CTranslate2) with int8_float16 weights:
    medium.en uses roughly 1.5-2.5 GB of VRAM; large-v3 about 3-4 GB.
  * Splitting uses ffmpeg stream copy (-c copy): no decoding, no re-encoding,
    nothing held in Python memory. Each chapter is a separate small ffmpeg call.
  * Every stage is cached next to the output, so a crash or Ctrl-C resumes
    where it stopped, and you can edit the break list and re-split without
    re-transcribing.

Stages (all outputs go in --out-dir):
  1. silences.json      ffmpeg silencedetect over the whole file (streamed)
  2. transcript.jsonl   Whisper segments, appended chunk by chunk (resumable)
     transcript.txt     human-readable [hh:mm:ss] transcript for checking
  3. breaks.csv         detected cut points + labels  <- review / edit this
  4. NN - Label.mp3     the split files

Requirements (see environment.yml for a ready-made conda env):
  pip install faster-whisper numpy nvidia-cublas-cu12
  ffmpeg and ffprobe on your PATH
  GPU: an NVIDIA driver that supports CUDA 12 (driver 525 or newer). The
       cuBLAS library from nvidia-cublas-cu12 is loaded automatically.
  (or run with --device cpu, which is slow but works anywhere)

Typical use:
  python split_audiobook.py book.mp3                    # everything
  python split_audiobook.py book.mp3 --dry-run          # stop after breaks.csv
  # ...edit out/breaks.csv (delete false hits, fix labels, add rows)...
  python split_audiobook.py book.mp3 --use-breaks       # split using your edits
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SR = 16000  # Whisper's sample rate


# ----------------------------------------------------------------------------
# ffmpeg helpers
# ----------------------------------------------------------------------------

def check_tools():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"error: {tool} not found on PATH")


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def detect_silences(path: Path, noise_db: float, min_dur: float) -> list[tuple[float, float]]:
    """Stream the whole file through silencedetect; returns [(start, end), ...]."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
           "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}",
           "-f", "null", "-"]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
    silences, start = [], None
    re_s = re.compile(r"silence_start:\s*(-?[\d.]+)")
    re_e = re.compile(r"silence_end:\s*([\d.]+)")
    for line in proc.stderr:  # line by line, never buffered whole
        if m := re_s.search(line):
            start = max(0.0, float(m.group(1)))
        elif (m := re_e.search(line)) and start is not None:
            silences.append((start, float(m.group(1))))
            start = None
    proc.wait()
    if proc.returncode != 0:
        sys.exit("error: ffmpeg silencedetect failed")
    return silences


def decode_chunk(path: Path, start: float, dur: float) -> np.ndarray:
    """Decode [start, start+dur) to 16 kHz mono float32 via ffmpeg pipe."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def plan_chunks(duration: float, silences, target: float, slack: float = 90.0):
    """Chunk boundaries near every `target` seconds, snapped into a silence."""
    mids = [(s + e) / 2 for s, e in silences]
    bounds, pos = [0.0], 0.0
    while duration - pos > target + slack:
        goal = pos + target
        near = [m for m in mids if abs(m - goal) <= slack and m > pos + 30]
        cut = min(near, key=lambda m: abs(m - goal)) if near else goal
        bounds.append(cut)
        pos = cut
    bounds.append(duration)
    return list(zip(bounds[:-1], bounds[1:]))


# ----------------------------------------------------------------------------
# Transcription (chunked, resumable)
# ----------------------------------------------------------------------------

def load_pip_cuda_libs():
    """Make the pip-installed NVIDIA libraries (nvidia-cublas-cu12, and
    nvidia-cudnn-cu12 if present) visible to CTranslate2, so no
    LD_LIBRARY_PATH / PATH editing is needed inside a conda env or venv.
    Silently does nothing if they aren't installed (e.g. system CUDA is used).
    """
    import ctypes
    import importlib.util
    import os

    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    root = Path(list(spec.submodule_search_locations)[0])
    if sys.platform == "win32":
        for sub in ("cublas", "cudnn", "cuda_runtime"):
            d = root / sub / "bin"
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]
    else:
        # Preload in dependency order; later dlopen() calls by soname then
        # resolve to these already-loaded copies.
        for sub, names in (("cuda_runtime", ["libcudart.so.12"]),
                           ("cublas", ["libcublasLt.so.12", "libcublas.so.12"]),
                           ("cudnn", ["libcudnn.so.9"])):
            for name in names:
                f = root / sub / "lib" / name
                if f.exists():
                    try:
                        ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
                    except OSError as e:
                        print(f"warning: could not load {f.name}: {e}")


def transcribe(path: Path, chunks, out_dir: Path, args) -> list[dict]:
    jsonl = out_dir / "transcript.jsonl"
    done_chunks, segments = set(), []
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done_chunks.add(rec["chunk"])
            segments.append(rec)

    todo = [(i, c) for i, c in enumerate(chunks) if i not in done_chunks]
    if todo:
        if args.device == "cuda":
            load_pip_cuda_libs()
        from faster_whisper import WhisperModel  # imported only when needed
        print(f"Loading Whisper model '{args.model}' on {args.device} "
              f"({args.compute_type})...")
        model = WhisperModel(args.model, device=args.device,
                             compute_type=args.compute_type)
        with jsonl.open("a", encoding="utf-8") as fh:
            for i, (c0, c1) in todo:
                t0 = time.time()
                audio = decode_chunk(path, c0, c1 - c0)
                segs, _ = model.transcribe(
                    audio,
                    language=args.language,
                    beam_size=args.beam_size,
                    vad_filter=True,                    # skip silence: faster
                    condition_on_previous_text=False,   # avoids runaway repeats
                )
                n = 0
                for s in segs:  # generator: decoded lazily
                    rec = {"chunk": i, "start": round(c0 + s.start, 3),
                           "end": round(c0 + s.end, 3), "text": s.text.strip()}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    segments.append(rec)
                    n += 1
                fh.flush()
                del audio
                print(f"  chunk {i + 1}/{len(chunks)} "
                      f"[{fmt(c0)}-{fmt(c1)}]: {n} segments, "
                      f"{time.time() - t0:.0f}s")
        del model

    segments.sort(key=lambda r: r["start"])
    with (out_dir / "transcript.txt").open("w", encoding="utf-8") as fh:
        for r in segments:
            fh.write(f"[{fmt(r['start'])}] {r['text']}\n")
    return segments


# ----------------------------------------------------------------------------
# Chapter / section detection
# ----------------------------------------------------------------------------

_NUMWORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
    "thirty forty fifty sixty seventy eighty ninety hundred and "
    "first second third fourth fifth sixth seventh eighth ninth tenth "
    "eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth "
    "eighteenth nineteenth twentieth thirtieth fortieth fiftieth"
).split()
_NUM = (r"(?:\d+|[ivxlcdm]+\b|(?:%s)(?:[\s-]+(?:%s))*)"
        % ("|".join(_NUMWORDS), "|".join(_NUMWORDS)))

# Headings that must be followed by a number ("Chapter Twelve", "Part 2").
NUMBERED = r"chapter|part|book|section|volume|act"
# Headings that stand alone ("Prologue.", "Epilogue").
STANDALONE = (r"prologue|epilogue|introduction|preface|foreword|interlude|"
              r"afterword|acknowledg(?:e)?ments|appendix|author'?s note|"
              r"opening credits|end credits")

HEAD_RE = re.compile(
    rf"^\W*(?:(?P<num>(?:{NUMBERED})\s+{_NUM})\b"
    rf"|(?P<solo>(?:{STANDALONE}))(?=\W|$))",
    re.IGNORECASE)


def find_headings(segments, extra_regex: str | None):
    extra = re.compile(extra_regex, re.IGNORECASE) if extra_regex else None
    hits = []
    for r in segments:
        text = r["text"]
        m = HEAD_RE.match(text)
        if m:
            label = (m.group("num") or m.group("solo")).strip()
        elif extra and (m2 := extra.search(text)):
            label = m2.group(0).strip()
        else:
            continue
        label = re.sub(r"\b[IVXLCDM]+\b", lambda m: m.group(0).upper(),
                       label.title(), flags=re.IGNORECASE)
        hits.append({"time": r["start"], "label": label, "text": text})
    return hits


def snap_to_silence(t: float, silences, before=4.0, after=1.5, lead=0.8):
    """Move a heading time to just inside the pause that precedes it.

    Returns (cut_time, pause_length). The cut keeps at most `lead` seconds of
    silence before the speech so each file starts cleanly.
    """
    cands = [(s, e) for s, e in silences if t - before <= e <= t + after]
    if not cands:
        return max(0.0, t - 0.3), 0.0
    s, e = max(cands, key=lambda se: se[1] - se[0])  # longest nearby pause
    return max((s + e) / 2, e - lead), e - s


def build_breaks(segments, silences, duration, args):
    breaks = []
    for h in find_headings(segments, args.extra_heading_regex):
        cut, pause = snap_to_silence(h["time"], silences)
        breaks.append({"time": round(cut, 3), "label": h["label"],
                       "kind": "heading", "pause_s": round(pause, 2),
                       "check": "" if pause >= args.min_heading_pause
                       else "no clear pause before heading",
                       "text": h["text"][:120]})

    if args.section_pause:  # unannounced scene breaks = long pauses
        for s, e in silences:
            if e - s >= args.section_pause:
                breaks.append({"time": round(max((s + e) / 2, e - 0.8), 3),
                               "label": "", "kind": "pause",
                               "pause_s": round(e - s, 2), "check": "",
                               "text": ""})

    # Sort, then drop breaks too close together (keep headings over pauses).
    breaks.sort(key=lambda b: (b["time"], b["kind"] != "heading"))
    kept = []
    for b in breaks:
        if b["time"] < args.min_length:  # right at the start of the book
            b["time"] = 0.0
        if kept and b["time"] - kept[-1]["time"] < args.min_length:
            prev = kept[-1]
            if b["kind"] == "heading" and prev["kind"] == "pause":
                kept[-1] = b
            elif b["kind"] == "heading" and prev["kind"] == "heading":
                prev["label"] += f" - {b['label']}"  # "Part Two - Chapter 2"
            continue
        if duration - b["time"] < args.min_length:
            continue
        kept.append(b)

    # Label unannounced sections ("Chapter 3 - Section 2"), and add an intro
    # piece for anything before the first break.
    if not kept or kept[0]["time"] > 0.0:
        kept.insert(0, {"time": 0.0, "label": "Opening", "kind": "start",
                        "pause_s": 0.0, "check": "", "text": ""})
    current, sub = "Opening", 1
    for b in kept:
        if b["time"] == 0.0:
            b["check"] = ""
        if b["kind"] == "pause":
            sub += 1
            b["label"] = f"{current} - Section {sub}"
        else:
            current, sub = b["label"], 1
    return kept


def write_breaks(path: Path, breaks):
    fields = ["time", "hms", "label", "kind", "pause_s", "check", "text"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for b in breaks:
            w.writerow({**b, "hms": fmt(b["time"])})


def read_breaks(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        # 'time' wins if present; otherwise accept hh:mm:ss(.ms) in 'hms'
        t = r.get("time", "").strip()
        out.append({"time": float(t) if t else parse_hms(r["hms"]),
                    "label": r.get("label", "").strip() or "Part"})
    return sorted(out, key=lambda b: b["time"])


# ----------------------------------------------------------------------------
# Splitting (stream copy: no decode, no RAM/GPU)
# ----------------------------------------------------------------------------

def split(path: Path, breaks, duration: float, out_dir: Path, reencode: bool):
    n = len(breaks)
    width = max(2, len(str(n)))
    ext = path.suffix if not reencode else ".mp3"
    for i, b in enumerate(breaks):
        start = b["time"]
        end = breaks[i + 1]["time"] if i + 1 < n else duration
        name = f"{i + 1:0{width}d} - {safe_name(b['label'])}{ext}"
        codec = (["-c:a", "libmp3lame", "-q:a", "2"] if reencode
                 else ["-c", "copy"])
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
               "-i", str(path), "-map", "0:a", *codec,
               "-metadata", f"title={b['label']}",
               "-metadata", f"track={i + 1}/{n}",
               str(out_dir / name)]
        subprocess.run(cmd, check=True)
        print(f"  {name}  [{fmt(start)} - {fmt(end)}]")


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------

def fmt(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def parse_hms(s: str) -> float:
    total = 0.0
    for part in s.strip().split(":"):
        total = total * 60 + float(part)
    return total


def safe_name(s: str) -> str:
    s = re.sub(r"[^\w \-.]", "", s).strip()
    return re.sub(r"\s+", " ", s)[:80] or "Part"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", type=Path, help="input .mp3")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="output folder (default: <audio name>_split)")

    g = p.add_argument_group("Whisper")
    g.add_argument("--model", default="medium.en",
                   help="faster-whisper model: small.en, medium.en, "
                        "large-v3, distil-large-v3 ... (default medium.en)")
    g.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    g.add_argument("--compute-type", default="int8_float16",
                   help="int8_float16 (low VRAM, default), float16, "
                        "int8 (use with --device cpu)")
    g.add_argument("--language", default="en")
    g.add_argument("--beam-size", type=int, default=5)
    g.add_argument("--chunk-minutes", type=float, default=15.0,
                   help="audio decoded per step; lower = less RAM")

    g = p.add_argument_group("Detection")
    g.add_argument("--silence-db", type=float, default=-35.0,
                   help="silence threshold in dB (raise to -30 for noisy "
                        "recordings, lower to -40 for very quiet ones)")
    g.add_argument("--silence-min", type=float, default=0.5,
                   help="shortest pause (s) recorded as silence")
    g.add_argument("--min-heading-pause", type=float, default=1.0,
                   help="flag headings with a shorter pause before them")
    g.add_argument("--section-pause", type=float, default=None,
                   help="ALSO split at any pause at least this long (s), "
                        "for unannounced scene breaks; try 3-5")
    g.add_argument("--min-length", type=float, default=60.0,
                   help="minimum length (s) of a split piece")
    g.add_argument("--extra-heading-regex", default=None,
                   help="extra regex for headings this book uses, "
                        r"e.g. '^\W*(day|track) \d+'")

    g = p.add_argument_group("Workflow")
    g.add_argument("--dry-run", action="store_true",
                   help="stop after writing breaks.csv")
    g.add_argument("--use-breaks", action="store_true",
                   help="split using the existing (edited) breaks.csv")
    g.add_argument("--reencode", action="store_true",
                   help="re-encode instead of stream copy (sample-exact "
                        "cuts, slower; stream copy is accurate to ~26 ms)")
    args = p.parse_args()

    check_tools()
    src = args.audio.resolve()
    if not src.exists():
        sys.exit(f"error: {src} not found")
    out_dir = (args.out_dir or src.with_name(src.stem + "_split")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(src)
    print(f"{src.name}: {fmt(duration)}  ->  {out_dir}")

    breaks_csv = out_dir / "breaks.csv"
    if args.use_breaks:
        if not breaks_csv.exists():
            sys.exit(f"error: {breaks_csv} not found; run without --use-breaks first")
        breaks = read_breaks(breaks_csv)
    else:
        sil_json = out_dir / "silences.json"
        if sil_json.exists():
            silences = [tuple(x) for x in json.loads(sil_json.read_text())]
        else:
            print("Detecting silences (streams the file once)...")
            silences = detect_silences(src, args.silence_db, args.silence_min)
            sil_json.write_text(json.dumps(silences))
        print(f"  {len(silences)} pauses found")

        chunks = plan_chunks(duration, silences, args.chunk_minutes * 60)
        print(f"Transcribing in {len(chunks)} chunks...")
        segments = transcribe(src, chunks, out_dir, args)

        breaks = build_breaks(segments, silences, duration, args)
        write_breaks(breaks_csv, breaks)
        flagged = sum(1 for b in breaks if b.get("check"))
        print(f"\n{len(breaks)} pieces -> {breaks_csv}"
              + (f"  ({flagged} flagged for checking)" if flagged else ""))
        for b in breaks:
            print(f"  {fmt(b['time'])}  {b['label']}"
                  + (f"   <- {b['check']}" if b.get("check") else ""))
        if args.dry_run:
            print("\nDry run: edit breaks.csv if needed, then re-run with --use-breaks")
            return

    print("\nSplitting (stream copy)...")
    split(src, breaks, duration, out_dir, args.reencode)
    print("Done.")


if __name__ == "__main__":
    main()
