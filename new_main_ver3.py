import argparse
import csv
import os
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

try:
    from difficulty_checker import estimate_difficulty_verbose
except Exception:
    estimate_difficulty_verbose = None


# ===== Text / voice comprehension comparison batch =====
# Scores keep the existing 0.0-3.0 language scale.
LANGUAGE_SENTENCE_WEIGHT = 0.60
LANGUAGE_VOCAB_WEIGHT = 0.40
LANGUAGE_SCORE_MAX = 3.0
FINAL_LOW_THRESHOLD = 1.0
FINAL_HIGH_THRESHOLD = 2.0

# Voice is supplemental only: it subtracts from the text score.
VOICE_PENALTY_MAX = 0.6
VOICE_FEATURE_WEIGHTS = {
    "pause_over_0_5": 0.25,
    "non_speech_time": 0.22,
    "short_utterance_segment": 0.18,
    "pause_over_1_0": 0.15,
    "silence_pause_count": 0.10,
    "speech_segment_count": 0.10,
}
VOICE_NORMALIZATION_LIMITS = {
    "pause_over_0_5_count": 6.0,
    "non_speech_time_sec": 8.0,
    "pause_over_1_0_count": 3.0,
    "short_utterance_segment_count": 8.0,
    "silence_pause_count": 12.0,
    "speech_segment_count": 18.0,
}

VOICE_FEATURE_COLUMNS = [
    "pause_over_0_5_count",
    "non_speech_time_sec",
    "pause_over_1_0_count",
    "short_utterance_segment_count",
    "silence_pause_count",
    "speech_segment_count",
]
OUTPUT_COLUMNS = [
    "file_name",
    "transcript_text",
    "sentence_difficulty_score",
    "specialized_vocab_difficulty",
    "text_only_score",
    "text_only_level",
    "voice_penalty",
    "text_voice_score",
    "text_voice_level",
    "level_changed",
    "voice_penalty_max",
    *VOICE_FEATURE_COLUMNS,
]

AUDIO_EXTENSIONS = {".wav", ".m4a"}
WAV_EXTENSION = ".wav"
M4A_EXTENSION = ".m4a"
SILENCE_FRAME_MS = 30
SILENCE_RMS_THRESHOLD = 0.015
MIN_PAUSE_SEC = 0.2
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE") or None
_whisper_model = None


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def to_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def get_voice_feature(features: dict | None, *names: str, default: float = 0.0) -> float:
    if not features:
        return default
    for name in names:
        if name in features and features[name] is not None:
            return to_float(features[name], default)
    return default


def normalize_count(value: float, limit: float) -> float:
    if limit <= 0:
        return 0.0
    return clamp(value / limit)


def calculate_voice_penalty(voice_features: dict | None) -> dict:
    """
    Calculate a supplemental voice penalty.

    Return keys match the existing function shape so callers can keep using
    ["voice_penalty"] and inspect details when needed.
    """
    if not voice_features:
        return {
            "voice_penalty": 0.0,
            "raw_penalty": 0.0,
            "cluster_multiplier": 1.0,
            "contributions": {},
            "normalized_features": {},
        }

    normalized_features = {
        "pause_over_0_5": normalize_count(
            get_voice_feature(voice_features, "pause_over_0_5_count", "pause_over_0_5"),
            VOICE_NORMALIZATION_LIMITS["pause_over_0_5_count"],
        ),
        "non_speech_time": normalize_count(
            get_voice_feature(voice_features, "non_speech_time_sec", "non_speech_time"),
            VOICE_NORMALIZATION_LIMITS["non_speech_time_sec"],
        ),
        "short_utterance_segment": normalize_count(
            get_voice_feature(
                voice_features,
                "short_utterance_segment_count",
                "short_utterance_segment",
            ),
            VOICE_NORMALIZATION_LIMITS["short_utterance_segment_count"],
        ),
        "pause_over_1_0": normalize_count(
            get_voice_feature(voice_features, "pause_over_1_0_count", "pause_over_1_0"),
            VOICE_NORMALIZATION_LIMITS["pause_over_1_0_count"],
        ),
        "silence_pause_count": normalize_count(
            get_voice_feature(voice_features, "silence_pause_count"),
            VOICE_NORMALIZATION_LIMITS["silence_pause_count"],
        ),
        "speech_segment_count": normalize_count(
            get_voice_feature(voice_features, "speech_segment_count"),
            VOICE_NORMALIZATION_LIMITS["speech_segment_count"],
        ),
    }

    raw_contributions = {
        name: VOICE_PENALTY_MAX * VOICE_FEATURE_WEIGHTS[name] * value
        for name, value in normalized_features.items()
    }
    raw_penalty = sum(raw_contributions.values())
    voice_penalty = clamp(raw_penalty, 0.0, VOICE_PENALTY_MAX)
    scale = voice_penalty / raw_penalty if raw_penalty > 0 else 0.0

    contributions = {
        name: {
            "normalized": normalized_features[name],
            "weight": VOICE_FEATURE_WEIGHTS[name],
            "raw_points": raw_contributions[name],
            "final_points": raw_contributions[name] * scale,
        }
        for name in normalized_features
    }

    return {
        "voice_penalty": voice_penalty,
        "raw_penalty": raw_penalty,
        "cluster_multiplier": 1.0,
        "contributions": contributions,
        "normalized_features": normalized_features,
    }


def calculate_language_score(
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: float,
) -> float:
    sentence_score = clamp(sentence_difficulty_score, 0.0, LANGUAGE_SCORE_MAX)
    vocab_score = clamp(specialized_vocab_difficulty, 0.0, LANGUAGE_SCORE_MAX)
    language_score = (
        LANGUAGE_SENTENCE_WEIGHT * sentence_score
        + LANGUAGE_VOCAB_WEIGHT * vocab_score
    )
    return clamp(language_score, 0.0, LANGUAGE_SCORE_MAX)


def classify_three_level(final_score: float) -> str:
    if final_score < FINAL_LOW_THRESHOLD:
        return "低"
    if final_score < FINAL_HIGH_THRESHOLD:
        return "中"
    return "高"


def load_sidecar_transcript(audio_path: Path) -> str:
    transcript_path = audio_path.with_suffix(".txt")
    if not transcript_path.exists():
        return ""
    return transcript_path.read_text(encoding="utf-8-sig").strip()


def ensure_imageio_ffmpeg_on_path():
    try:
        import imageio_ffmpeg
    except ModuleNotFoundError:
        return

    ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    link_dir = Path("/tmp/whisper_ffmpeg")
    link_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_link = link_dir / "ffmpeg"

    if not ffmpeg_link.exists():
        try:
            ffmpeg_link.symlink_to(ffmpeg_exe)
        except FileExistsError:
            pass
        except OSError:
            link_dir = ffmpeg_exe.parent

    current_path = os.getenv("PATH", "")
    link_dir_str = str(link_dir)
    if link_dir_str not in current_path.split(os.pathsep):
        os.environ["PATH"] = link_dir_str + os.pathsep + current_path


def get_whisper_model():
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    ensure_imageio_ffmpeg_on_path()
    try:
        import whisper
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "Whisperが見つかりません。同名.txtを置くか、--skip-transcription を指定してください。"
        ) from e

    print(f"[Whisper] loading model: {WHISPER_MODEL_NAME}")
    if WHISPER_DEVICE:
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME, device=WHISPER_DEVICE)
    else:
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    return _whisper_model


def transcribe_audio_file(audio_path: Path, skip_transcription: bool = False) -> str:
    sidecar_transcript = load_sidecar_transcript(audio_path)
    if sidecar_transcript:
        return sidecar_transcript
    if skip_transcription:
        return ""

    model = get_whisper_model()
    use_fp16 = False
    if WHISPER_DEVICE and WHISPER_DEVICE != "cpu":
        use_fp16 = True
    else:
        try:
            import torch

            use_fp16 = bool(torch.cuda.is_available())
        except Exception:
            use_fp16 = False

    result = model.transcribe(
        str(audio_path),
        language="ja",
        task="transcribe",
        fp16=use_fp16,
    )
    return str(result.get("text", "")).strip()


def find_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    try:
        import imageio_ffmpeg
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "m4aをwavへ変換するにはffmpegが必要です。ffmpegをインストールするか "
            "`pip install imageio-ffmpeg` を実行してください。"
        ) from e

    return str(imageio_ffmpeg.get_ffmpeg_exe())


def convert_m4a_to_wav(input_path: Path, output_path: Path):
    command = [
        find_ffmpeg(),
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_path),
    ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"m4aからwavへの変換に失敗しました: {input_path}\n{detail}")


def read_wav_mono_samples(audio_path: Path) -> tuple[list[float], int]:
    with wave.open(str(audio_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 1:
        raw = [(value - 128) / 128.0 for value in struct.unpack(f"{len(frames)}B", frames)]
    elif sample_width == 2:
        count = len(frames) // 2
        raw = [value / 32768.0 for value in struct.unpack(f"{count}h", frames)]
    elif sample_width == 4:
        count = len(frames) // 4
        raw = [value / 2147483648.0 for value in struct.unpack(f"{count}i", frames)]
    else:
        raise ValueError(f"unsupported wav sample width: {sample_width}")

    if channels <= 1:
        return raw, frame_rate

    mono = []
    for i in range(0, len(raw), channels):
        mono.append(sum(raw[i:i + channels]) / channels)
    return mono, frame_rate


def merge_segments(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not segments:
        return []

    merged = [segments[0]]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def extract_voice_features_from_wav(audio_path: Path) -> dict:
    samples, sample_rate = read_wav_mono_samples(audio_path)
    if not samples or sample_rate <= 0:
        return {column: 0.0 for column in VOICE_FEATURE_COLUMNS}

    frame_size = max(1, int(sample_rate * SILENCE_FRAME_MS / 1000))
    frame_sec = frame_size / sample_rate
    rms_values = []

    for start in range(0, len(samples), frame_size):
        frame = samples[start:start + frame_size]
        if not frame:
            continue
        rms = (sum(sample * sample for sample in frame) / len(frame)) ** 0.5
        rms_values.append(rms)

    if not rms_values:
        return {column: 0.0 for column in VOICE_FEATURE_COLUMNS}

    threshold = max(SILENCE_RMS_THRESHOLD, max(rms_values) * 0.08)
    segments = []
    current_kind = None
    current_start = 0.0

    for index, rms in enumerate(rms_values):
        kind = "silence" if rms < threshold else "speech"
        current_time = index * frame_sec
        if current_kind is None:
            current_kind = kind
            current_start = current_time
            continue
        if kind != current_kind:
            segments.append((current_kind, current_start, current_time))
            current_kind = kind
            current_start = current_time

    total_duration = len(samples) / sample_rate
    segments.append((current_kind, current_start, total_duration))

    silence_segments = [
        (start, end)
        for kind, start, end in segments
        if kind == "silence" and end > start
    ]
    speech_segments = merge_segments([
        (start, end)
        for kind, start, end in segments
        if kind == "speech" and end > start
    ])
    pause_segments = [
        (start, end)
        for start, end in silence_segments
        if end - start >= MIN_PAUSE_SEC
    ]

    return {
        "pause_over_0_5_count": sum(1 for start, end in pause_segments if end - start > 0.5),
        "non_speech_time_sec": safe_round(sum(end - start for start, end in silence_segments), 4),
        "pause_over_1_0_count": sum(1 for start, end in pause_segments if end - start > 1.0),
        "short_utterance_segment_count": sum(
            1 for start, end in speech_segments if end - start < 1.0
        ),
        "silence_pause_count": len(pause_segments),
        "speech_segment_count": len(speech_segments),
    }


def estimate_specialized_vocab_difficulty(text: str) -> float:
    tokens = [
        token
        for token in re.split(r"[、。・,.\s/()［］\[\]{}<>「」『』【】…!:;?？]+", text)
        if len(token) >= 2 and not token.isdigit()
    ]
    if not tokens:
        return 0.0

    scored = []
    try:
        from difficulty_checker import _load_dictionary

        dictionary = _load_dictionary()
    except Exception:
        dictionary = {}

    for token in tokens:
        if token in dictionary:
            scored.append(float(dictionary[token]))
            continue
        partial_scores = [
            float(score)
            for word, score in dictionary.items()
            if len(word) >= 2 and word in token
        ]
        if partial_scores:
            scored.append(max(partial_scores))

    high_scores = [score for score in scored if score >= 2.0]
    if high_scores:
        return clamp(sum(high_scores) / len(high_scores), 0.0, LANGUAGE_SCORE_MAX)

    long_terms = [token for token in tokens if len(token) >= 5]
    if long_terms:
        return 1.0
    return 0.0


def estimate_text_scores(transcript_text: str) -> tuple[float, float]:
    if not transcript_text:
        return 0.0, 0.0

    if estimate_difficulty_verbose is None:
        sentence_difficulty_score = 2.0
    else:
        sentence_difficulty_score = estimate_difficulty_verbose(transcript_text)

    specialized_vocab_difficulty = estimate_specialized_vocab_difficulty(transcript_text)
    return sentence_difficulty_score, specialized_vocab_difficulty


def build_comparison_row(row: dict) -> dict:
    sentence_difficulty_score = to_float(row.get("sentence_difficulty_score"))
    specialized_vocab_difficulty = to_float(row.get("specialized_vocab_difficulty"))
    language_score = calculate_language_score(
        sentence_difficulty_score=sentence_difficulty_score,
        specialized_vocab_difficulty=specialized_vocab_difficulty,
    )

    text_only_score = language_score
    text_only_level = classify_three_level(text_only_score)

    voice_features = {
        column: to_float(row.get(column))
        for column in VOICE_FEATURE_COLUMNS
    }
    voice_penalty = calculate_voice_penalty(voice_features)["voice_penalty"]
    text_voice_score = clamp(text_only_score - voice_penalty, 0.0, LANGUAGE_SCORE_MAX)
    text_voice_level = classify_three_level(text_voice_score)

    result = {
        "file_name": row.get("file_name", ""),
        "transcript_text": row.get("transcript_text", ""),
        "sentence_difficulty_score": safe_round(sentence_difficulty_score),
        "specialized_vocab_difficulty": safe_round(specialized_vocab_difficulty),
        "text_only_score": safe_round(text_only_score),
        "text_only_level": text_only_level,
        "voice_penalty": safe_round(voice_penalty),
        "text_voice_score": safe_round(text_voice_score),
        "text_voice_level": text_voice_level,
        "level_changed": text_only_level != text_voice_level,
        "voice_penalty_max": VOICE_PENALTY_MAX,
    }
    result.update(voice_features)
    return result


def build_comparison_row_from_audio(
    audio_path: Path,
    skip_transcription: bool = False,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="comprehension_audio_") as temp_dir:
        analysis_audio_path = audio_path
        if audio_path.suffix.lower() == M4A_EXTENSION:
            analysis_audio_path = Path(temp_dir) / f"{audio_path.stem}.wav"
            convert_m4a_to_wav(audio_path, analysis_audio_path)

        transcript_text = load_sidecar_transcript(audio_path)
        if not transcript_text:
            transcript_text = transcribe_audio_file(
                analysis_audio_path,
                skip_transcription=skip_transcription,
            )

        sentence_difficulty_score, specialized_vocab_difficulty = estimate_text_scores(transcript_text)
        voice_features = extract_voice_features_from_wav(analysis_audio_path)

    row = {
        "file_name": audio_path.name,
        "transcript_text": transcript_text,
        "sentence_difficulty_score": sentence_difficulty_score,
        "specialized_vocab_difficulty": specialized_vocab_difficulty,
        **voice_features,
    }
    return build_comparison_row(row)


def collect_audio_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(f"input must be .wav or .m4a: {input_path}")
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        )
    raise FileNotFoundError(f"input path not found: {input_path}")


def run_batch(input_path: Path, output_csv: Path, skip_transcription: bool = False) -> int:
    audio_files = collect_audio_files(input_path)
    results = [
        build_comparison_row_from_audio(audio_path, skip_transcription=skip_transcription)
        for audio_path in audio_files
    ]

    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    return len(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare text-only and text-plus-voice comprehension estimates from WAV/M4A."
    )
    parser.add_argument("input_audio", type=Path, help="Input .wav/.m4a file or directory.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("comprehension_comparison_results.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--voice-penalty-max",
        type=float,
        default=VOICE_PENALTY_MAX,
        help="Maximum voice penalty. Default: 0.6",
    )
    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Do not run Whisper. Use same-name .txt sidecar if present; otherwise transcript is empty.",
    )
    return parser.parse_args()


def main():
    global VOICE_PENALTY_MAX

    args = parse_args()
    VOICE_PENALTY_MAX = clamp(args.voice_penalty_max, 0.0, LANGUAGE_SCORE_MAX)
    count = run_batch(
        args.input_audio,
        args.output,
        skip_transcription=args.skip_transcription,
    )
    print(f"Saved {count} rows to {args.output}")


if __name__ == "__main__":
    main()
