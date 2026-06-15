#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def bootstrap_cuda_library_path() -> None:
    if os.environ.get("STT_CUDA_LIBS_BOOTSTRAPPED") == "1":
        return

    site_packages = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    candidate_dirs = [
        site_packages / "nvidia/cublas/lib",
        site_packages / "nvidia/cudnn/lib",
        site_packages / "nvidia/cuda_nvrtc/lib",
    ]
    lib_dirs = [str(path) for path in candidate_dirs if path.exists()]
    if not lib_dirs:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = [part for part in current.split(":") if part]
    missing = [path for path in lib_dirs if path not in current_parts]
    if not missing:
        return

    env = os.environ.copy()
    env["STT_CUDA_LIBS_BOOTSTRAPPED"] = "1"
    env["LD_LIBRARY_PATH"] = ":".join(missing + current_parts)
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float | None = None
    speaker: str | None = None


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[Word] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe long audio locally with faster-whisper, with optional speaker diarization."
    )
    parser.add_argument("input", type=Path, help="Audio or video file to transcribe.")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model", default="large-v3-turbo", help="Whisper model name or local model path.")
    parser.add_argument("--language", default="fr", help="Language code, or 'auto' for detection.")
    parser.add_argument("--device", default="auto", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--compute-type", default="auto", help="Example: auto, float16, int8_float16, int8.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--vad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--word-timestamps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--diarize", action="store_true", help="Assign speaker labels with pyannote.audio.")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Hugging Face token for pyannote models.")
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument(
        "--formats",
        default="txt,plain,json,srt,vtt",
        help="Comma-separated exports: txt,plain,json,srt,vtt.",
    )
    parser.add_argument("--keep-wav", action="store_true", help="Keep normalized 16 kHz mono WAV next to outputs.")
    return parser.parse_args()


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required. Install it first, then rerun this command.")


def normalize_audio(input_path: Path, work_dir: Path) -> Path:
    output_path = work_dir / "audio_16k_mono.wav"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path


def load_faster_whisper() -> tuple[Any, Any, Any]:
    try:
        import ctranslate2
        from faster_whisper import BatchedInferencePipeline, WhisperModel
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: faster-whisper. Install with: "
            "python -m pip install -r requirements.txt"
        ) from exc
    return WhisperModel, BatchedInferencePipeline, ctranslate2


def resolve_runtime(device_arg: str, compute_type_arg: str, ctranslate2: Any) -> tuple[str, str]:
    cuda_count = ctranslate2.get_cuda_device_count()
    if device_arg == "auto":
        device = "cuda" if cuda_count > 0 else "cpu"
    else:
        device = device_arg

    if device == "cuda" and cuda_count == 0:
        raise SystemExit(
            "CUDA was requested, but no CUDA device is visible to ctranslate2. "
            "Check nvidia-smi/driver access, or rerun with --device cpu --compute-type int8."
        )

    if compute_type_arg != "auto":
        return device, compute_type_arg
    if device == "cuda":
        return device, "float16"
    return device, "int8"


def transcribe(audio_path: Path, args: argparse.Namespace) -> tuple[list[Segment], dict[str, Any]]:
    WhisperModel, BatchedInferencePipeline, ctranslate2 = load_faster_whisper()
    device, compute_type = resolve_runtime(args.device, args.compute_type, ctranslate2)
    model = WhisperModel(args.model, device=device, compute_type=compute_type)
    transcriber = BatchedInferencePipeline(model=model) if args.batch_size > 1 else model
    language = None if args.language == "auto" else args.language

    transcribe_kwargs: dict[str, Any] = {
        "language": language,
        "beam_size": args.beam_size,
        "vad_filter": args.vad,
        "word_timestamps": args.word_timestamps,
        "without_timestamps": False,
    }
    if args.batch_size > 1:
        transcribe_kwargs["batch_size"] = args.batch_size

    raw_segments, info = transcriber.transcribe(
        str(audio_path),
        **transcribe_kwargs,
    )

    segments: list[Segment] = []
    for idx, item in enumerate(raw_segments):
        words = None
        if item.words:
            words = [
                Word(
                    start=float(word.start),
                    end=float(word.end),
                    word=word.word,
                    probability=getattr(word, "probability", None),
                )
                for word in item.words
            ]
        segments.append(
            Segment(
                id=idx,
                start=float(item.start),
                end=float(item.end),
                text=item.text.strip(),
                words=words,
            )
        )

    metadata = {
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "duration": getattr(info, "duration", None),
        "model": args.model,
        "device": device,
        "compute_type": compute_type,
    }
    return segments, metadata


def diarize(audio_path: Path, segments: list[Segment], args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.hf_token:
        raise SystemExit("Diarization requires a Hugging Face token. Set HF_TOKEN or pass --hf-token.")
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: pyannote.audio. Install diarization extras with: "
            "python -m pip install pyannote.audio"
        ) from exc

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=args.hf_token)
    diarization_kwargs: dict[str, int] = {}
    if args.min_speakers is not None:
        diarization_kwargs["min_speakers"] = args.min_speakers
    if args.max_speakers is not None:
        diarization_kwargs["max_speakers"] = args.max_speakers

    annotation = pipeline(str(audio_path), **diarization_kwargs)
    speaker_turns = [
        {"start": float(turn.start), "end": float(turn.end), "speaker": speaker}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]

    for segment in segments:
        segment.speaker = best_speaker(segment.start, segment.end, speaker_turns)
        if segment.words:
            for word in segment.words:
                word.speaker = best_speaker(word.start, word.end, speaker_turns)

    return speaker_turns


def best_speaker(start: float, end: float, speaker_turns: list[dict[str, Any]]) -> str | None:
    scores: dict[str, float] = {}
    for turn in speaker_turns:
        overlap = max(0.0, min(end, turn["end"]) - max(start, turn["start"]))
        if overlap > 0:
            scores[turn["speaker"]] = scores.get(turn["speaker"], 0.0) + overlap
    if not scores:
        return None
    return max(scores.items(), key=lambda item: item[1])[0]


def timestamp_srt(seconds: float) -> str:
    ms = round(seconds * 1000)
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def timestamp_vtt(seconds: float) -> str:
    return timestamp_srt(seconds).replace(",", ".")


def format_duration(seconds: float) -> str:
    total = round(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02}m {secs:02}s"
    if minutes:
        return f"{minutes}m {secs:02}s"
    return f"{seconds:.2f}s"


def display_text(segment: Segment) -> str:
    if segment.speaker:
        return f"{segment.speaker}: {segment.text}"
    return segment.text


def write_txt(path: Path, segments: list[Segment]) -> None:
    lines = []
    for segment in segments:
        stamp = timestamp_vtt(segment.start)
        lines.append(f"[{stamp}] {display_text(segment)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plain(path: Path, segments: list[Segment]) -> None:
    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
    path.write_text(text.strip() + "\n", encoding="utf-8")


def write_srt(path: Path, segments: list[Segment]) -> None:
    blocks = []
    for index, segment in enumerate(segments, start=1):
        blocks.append(
            f"{index}\n"
            f"{timestamp_srt(segment.start)} --> {timestamp_srt(segment.end)}\n"
            f"{display_text(segment)}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_vtt(path: Path, segments: list[Segment]) -> None:
    blocks = ["WEBVTT\n"]
    for segment in segments:
        blocks.append(
            f"{timestamp_vtt(segment.start)} --> {timestamp_vtt(segment.end)}\n"
            f"{display_text(segment)}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_json(path: Path, segments: list[Segment], metadata: dict[str, Any], speaker_turns: list[dict[str, Any]]) -> None:
    payload = {
        "metadata": metadata,
        "speaker_turns": speaker_turns,
        "segments": [asdict(segment) for segment in segments],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_outputs(
    output_dir: Path,
    stem: str,
    formats: set[str],
    segments: list[Segment],
    metadata: dict[str, Any],
    speaker_turns: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if "txt" in formats:
        write_txt(output_dir / f"{stem}.txt", segments)
    if "plain" in formats:
        write_plain(output_dir / f"{stem}.plain.txt", segments)
    if "json" in formats:
        write_json(output_dir / f"{stem}.json", segments, metadata, speaker_turns)
    if "srt" in formats:
        write_srt(output_dir / f"{stem}.srt", segments)
    if "vtt" in formats:
        write_vtt(output_dir / f"{stem}.vtt", segments)


def main() -> int:
    bootstrap_cuda_library_path()
    started_at = time.perf_counter()
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    formats = {item.strip().lower() for item in args.formats.split(",") if item.strip()}
    supported = {"txt", "plain", "json", "srt", "vtt"}
    unknown = formats - supported
    if unknown:
        raise SystemExit(f"Unsupported format(s): {', '.join(sorted(unknown))}")

    require_ffmpeg()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    with tempfile.TemporaryDirectory(prefix="stt-") as tmp:
        tmp_path = Path(tmp)
        audio_path = normalize_audio(input_path, tmp_path)
        if args.keep_wav:
            kept_wav = args.output_dir / f"{stem}.16k-mono.wav"
            shutil.copy2(audio_path, kept_wav)
            audio_path = kept_wav

        segments, metadata = transcribe(audio_path, args)
        speaker_turns: list[dict[str, Any]] = []
        if args.diarize:
            speaker_turns = diarize(audio_path, segments, args)
        elapsed_seconds = time.perf_counter() - started_at
        audio_duration = float(metadata["duration"] or 0.0)
        audio_seconds_per_second = audio_duration / elapsed_seconds if elapsed_seconds > 0 else 0.0
        audio_minutes_per_second = audio_seconds_per_second / 60.0
        realtime_factor = elapsed_seconds / audio_duration if audio_duration > 0 else 0.0
        metadata["performance"] = {
            "audio_duration_seconds": audio_duration,
            "elapsed_seconds": elapsed_seconds,
            "audio_seconds_per_second": audio_seconds_per_second,
            "audio_minutes_per_second": audio_minutes_per_second,
            "realtime_factor": realtime_factor,
        }
        export_outputs(args.output_dir, stem, formats, segments, metadata, speaker_turns)

    print(f"Wrote {', '.join(sorted(formats))} output(s) to {args.output_dir.resolve()}")
    print(
        "Stats: "
        f"audio={format_duration(audio_duration)}, "
        f"elapsed={format_duration(elapsed_seconds)}, "
        f"speed={audio_seconds_per_second:.2f}s audio/s "
        f"({audio_minutes_per_second:.3f}min audio/s), "
        f"realtime_factor={realtime_factor:.3f}x"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"Command failed with exit code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        raise SystemExit(exc.returncode)
