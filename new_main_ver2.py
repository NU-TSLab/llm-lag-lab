# ▶️ main_level.py 最新2/24
# - ragdb_hier を使った階層型RAG版（domain / level 付き）
# - 理解度推定ロジックは main_query2.py とほぼ同じ

import os
import re
import sys
import json
import datetime
import time
from collections import Counter
from pathlib import Path

TEST_VOICE_ONLY = "--test-voice" in sys.argv

try:
    import psycopg2
    import torch
    import torch.nn.functional as F
    from dotenv import load_dotenv
    from embedding_utils import PlamoEmbedder
    from ldst_state_tracker import LDSTStateTracker
    from prompter import Prompter
    from gpt_state_generator_oss import GPTStateLLM
    from response_generator_oss import GPTResponder
    from specialized_utils import (
        extract_named_entities,
        get_specialized_difficulty_for_terms,
        vec_literal,
    )
except ModuleNotFoundError:
    if not TEST_VOICE_ONLY:
        raise
    psycopg2 = None
    torch = None
    F = None

    def load_dotenv(*args, **kwargs):
        return None

    PlamoEmbedder = None
    LDSTStateTracker = None
    Prompter = None
    GPTStateLLM = None
    GPTResponder = None
    extract_named_entities = None
    get_specialized_difficulty_for_terms = None
    vec_literal = None

load_dotenv(Path(__file__).parent / ".env")


# 難易度系はこれまで通り ragdb を使用
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb"
# 階層RAGは ragdb_hier を使用
HIER_RAG_CONNECTION_STRING = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb_hier"

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3          # 上位何件を「RAG上位チャンク」として扱うか
STATE_LOG_DIR = "./ldst_logs"
os.makedirs(STATE_LOG_DIR, exist_ok=True)
CHUNK_LOG_DIR = "./used_chunks"
os.makedirs(CHUNK_LOG_DIR, exist_ok=True)

# ===== 音声特徴量を補助指標にした理解度推定設定 =====
# 従来の言語側スコアに合わせ、理解度スコアは0〜3系で扱う。
# 言語情報を主、音声情報を補助ペナルティとして扱う。
LANGUAGE_SENTENCE_WEIGHT = 0.60
LANGUAGE_VOCAB_WEIGHT = 0.40
LANGUAGE_SCORE_MAX = 3.0
FINAL_LOW_THRESHOLD = 1.0
FINAL_HIGH_THRESHOLD = 2.0

# 音声情報は全体の約20%相当の補助ペナルティとして扱う。
VOICE_PENALTY_MAX = LANGUAGE_SCORE_MAX * 0.20
VOICE_FEATURE_WEIGHTS = {
    "repeat": 0.25,
    "silence_rate": 0.20,
    "long_silence": 0.15,
    "filler": 0.15,
    "disfluency_total": 0.10,
    "speech_rate": 0.10,
    "prolongation_block": 0.05,
}
VOICE_NORMALIZATION_LIMITS = {
    "repeat_count": 3.0,
    "silence_rate": 0.50,
    "long_silence_count": 3.0,
    "filler_count": 5.0,
    "filler_rate": 0.15,
    "disfluency_total_count": 8.0,
    "slow_mora_per_sec": 4.0,
    "fast_mora_per_sec": 9.0,
    "prolongation_count": 4.0,
    "block_count": 4.0,
}
VOICE_CLUSTER_MULTIPLIERS = {
    "low": 0.85,
    "middle": 1.00,
    "mid": 1.00,
    "high": 1.15,
    "低": 0.85,
    "中": 1.00,
    "高": 1.15,
    0: 0.85,
    1: 1.00,
    2: 1.15,
}

def estimate_comprehension_single_turn_llm(
    llm,
    query: str,
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: int,
) -> str:
    """
    入力文単体（履歴なし）で理解度を LLM のみに推定させる。
    出力は必ず「理解度: 低/中/高」の1行に揃える。
    """
    prompt = (
        "あなたはユーザーの入力文『単体』から、ユーザー理解度を推定する分類器です。\n"
        "対話履歴や前後関係は一切使わず、この入力文だけで判断してください。\n\n"
        f"【入力文】\n{query}\n\n"
        "- 理解度: 低 → 平易な語彙・短文・説明要求が中心、専門語がほぼない\n"
        "- 理解度: 高 → 専門語がある/多い、条件整理や検証・比較など論理的な問い\n"
        "- 理解度: 中 → 上記の中間\n\n"
        "重要: 出力は必ず次の形式の1行だけ。\n"
        "理解度: 低\n"
        "理解度: 中\n"
        "理解度: 高\n"
    )

    out = llm.generate_state(prompt).strip()
    m = re.search(r"理解度\s*[:：]\s*(低|中|高)", out)
    return m.group(1) if m else "中"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def get_voice_feature(features: dict | None, *names: str, default: float = 0.0) -> float:
    if not features:
        return default
    for name in names:
        if name in features and features[name] is not None:
            try:
                return float(features[name])
            except (TypeError, ValueError):
                return default
    return default


def normalize_count(value: float, limit: float) -> float:
    if limit <= 0:
        return 0.0
    return clamp(value / limit)


def normalize_speech_rate(mora_per_sec: float) -> float:
    """
    話速は速い/遅いだけで理解度を断定しない。
    ただし極端に遅い場合は迷いの補助指標として強めに、極端に速い場合は軽めに扱う。
    """
    slow_boundary = VOICE_NORMALIZATION_LIMITS["slow_mora_per_sec"]
    fast_boundary = VOICE_NORMALIZATION_LIMITS["fast_mora_per_sec"]
    if mora_per_sec <= 0:
        return 0.0
    if mora_per_sec < slow_boundary:
        return clamp((slow_boundary - mora_per_sec) / slow_boundary)
    if mora_per_sec > fast_boundary:
        return clamp((mora_per_sec - fast_boundary) / fast_boundary * 0.5)
    return 0.0


def calculate_voice_penalty(voice_features: dict | None) -> dict:
    """
    音声特徴量から最大 VOICE_PENALTY_MAX 点のペナルティを計算する。
    音声情報は理解度そのものではなく、迷い・沈黙・繰り返しの補助指標として扱う。
    """
    if not voice_features:
        return {
            "voice_penalty": 0.0,
            "raw_penalty": 0.0,
            "cluster_multiplier": 1.0,
            "contributions": {},
            "normalized_features": {},
        }

    repeat_norm = normalize_count(
        get_voice_feature(voice_features, "repeat_count", "repetition_count", "repetitions"),
        VOICE_NORMALIZATION_LIMITS["repeat_count"],
    )
    silence_rate_norm = normalize_count(
        get_voice_feature(voice_features, "silence_rate", "silent_ratio"),
        VOICE_NORMALIZATION_LIMITS["silence_rate"],
    )
    long_silence_norm = normalize_count(
        get_voice_feature(voice_features, "long_silence_count", "long_pause_count"),
        VOICE_NORMALIZATION_LIMITS["long_silence_count"],
    )

    filler_count_norm = normalize_count(
        get_voice_feature(voice_features, "filler_count"),
        VOICE_NORMALIZATION_LIMITS["filler_count"],
    )
    filler_rate_norm = normalize_count(
        get_voice_feature(voice_features, "filler_rate", "filler_ratio"),
        VOICE_NORMALIZATION_LIMITS["filler_rate"],
    )
    filler_norm = max(filler_count_norm, filler_rate_norm)

    disfluency_total_norm = normalize_count(
        get_voice_feature(
            voice_features,
            "disfluency_total_count",
            "disfluency_total",
            "filler_block_prolongation_count",
        ),
        VOICE_NORMALIZATION_LIMITS["disfluency_total_count"],
    )

    speech_rate_norm = normalize_speech_rate(
        get_voice_feature(
            voice_features,
            "mora_per_sec",
            "speech_rate_mora_per_sec",
            "mora_rate",
        )
    )

    prolongation_norm = normalize_count(
        get_voice_feature(voice_features, "prolongation_count", "long_vowel_count"),
        VOICE_NORMALIZATION_LIMITS["prolongation_count"],
    )
    block_norm = normalize_count(
        get_voice_feature(voice_features, "block_count", "stuck_count", "sound_block_count"),
        VOICE_NORMALIZATION_LIMITS["block_count"],
    )
    prolongation_block_norm = max(prolongation_norm, block_norm)

    normalized_features = {
        "repeat": repeat_norm,
        "silence_rate": silence_rate_norm,
        "long_silence": long_silence_norm,
        "filler": filler_norm,
        "disfluency_total": disfluency_total_norm,
        "speech_rate": speech_rate_norm,
        "prolongation_block": prolongation_block_norm,
    }

    raw_contributions = {
        name: VOICE_PENALTY_MAX * VOICE_FEATURE_WEIGHTS[name] * value
        for name, value in normalized_features.items()
    }
    raw_penalty = sum(raw_contributions.values())

    cluster = voice_features.get("voice_cluster", voice_features.get("cluster", "middle"))
    cluster_multiplier = VOICE_CLUSTER_MULTIPLIERS.get(cluster, 1.0)
    voice_penalty = min(raw_penalty * cluster_multiplier, VOICE_PENALTY_MAX)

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
        "cluster_multiplier": cluster_multiplier,
        "contributions": contributions,
        "normalized_features": normalized_features,
    }


def calculate_language_score(
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: float,
) -> float:
    """
    従来の言語情報ベースのスコアをそのまま使う。
    文章難易度:専門語彙難易度 = 6:4 で0〜3系のスコアにする。
    """
    sentence_score = clamp(sentence_difficulty_score, 0.0, LANGUAGE_SCORE_MAX)
    vocab_score = clamp(specialized_vocab_difficulty, 0.0, LANGUAGE_SCORE_MAX)
    language_score = (
        LANGUAGE_SENTENCE_WEIGHT * sentence_score
        + LANGUAGE_VOCAB_WEIGHT * vocab_score
    )
    return clamp(language_score, 0.0, LANGUAGE_SCORE_MAX)


def calculate_final_score(language_score: float, voice_penalty: float) -> float:
    return clamp(language_score - min(voice_penalty, VOICE_PENALTY_MAX), 0.0, LANGUAGE_SCORE_MAX)


def classify_three_level(final_score: float) -> str:
    if final_score < FINAL_LOW_THRESHOLD:
        return "低"
    if final_score < FINAL_HIGH_THRESHOLD:
        return "中"
    return "高"


def estimate_comprehension_with_voice(
    language_level: str,
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: float,
    voice_features: dict | None = None,
) -> dict:
    language_score = calculate_language_score(
        sentence_difficulty_score=sentence_difficulty_score,
        specialized_vocab_difficulty=specialized_vocab_difficulty,
    )
    voice_penalty_info = calculate_voice_penalty(voice_features)
    final_score = calculate_final_score(
        language_score=language_score,
        voice_penalty=voice_penalty_info["voice_penalty"],
    )
    final_level = classify_three_level(final_score)

    return {
        "language_level": language_level,
        "language_score": language_score,
        "voice_penalty": voice_penalty_info["voice_penalty"],
        "final_score": final_score,
        "final_level": final_level,
        "voice_penalty_detail": voice_penalty_info,
    }


def print_voice_contributions(assessment: dict):
    print("【音声特徴量による補助ペナルティ】")
    print(f"  language_level: {assessment['language_level']}")
    print(f"  language_score: {assessment['language_score']:.2f}")
    print(f"  voice_penalty: {assessment['voice_penalty']:.2f}")
    print(f"  final_score: {assessment['final_score']:.2f}")
    print(f"  final_level: {assessment['final_level']}")
    detail = assessment.get("voice_penalty_detail", {})
    print(f"  cluster_multiplier: {detail.get('cluster_multiplier', 1.0):.2f}")
    for name, info in detail.get("contributions", {}).items():
        print(
            f"  - {name}: normalized={info['normalized']:.3f}, "
            f"weight={info['weight']:.2f}, points={info['final_points']:.2f}"
        )


def load_voice_features_for_turn() -> dict | None:
    """
    音声特徴量は外部モジュールから渡される想定。
    CLI実験では VOICE_FEATURES_JSON または VOICE_FEATURES_PATH から任意に読み込める。
    """
    json_text = os.getenv("VOICE_FEATURES_JSON", "").strip()
    if json_text:
        try:
            return json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"⚠️ VOICE_FEATURES_JSON の解析に失敗: {e}")
            return None

    path = os.getenv("VOICE_FEATURES_PATH", "").strip()
    if path:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ VOICE_FEATURES_PATH の読み込みに失敗: {e}")
            return None

    return None


def run_voice_feature_tests():
    print("[TEST] voice penalty")
    cases = [
        (
            "fluent_high_language",
            "高",
            2.7,
            2,
            {
                "repeat_count": 0,
                "silence_rate": 0.05,
                "long_silence_count": 0,
                "filler_count": 0,
                "filler_rate": 0.0,
                "disfluency_total_count": 0,
                "mora_per_sec": 6.0,
                "prolongation_count": 0,
                "block_count": 0,
                "voice_cluster": "low",
            },
        ),
        (
            "hesitant_middle_language",
            "中",
            2.0,
            1,
            {
                "repeat_count": 2,
                "silence_rate": 0.30,
                "long_silence_count": 2,
                "filler_count": 4,
                "filler_rate": 0.10,
                "disfluency_total_count": 6,
                "mora_per_sec": 3.0,
                "prolongation_count": 2,
                "block_count": 1,
                "voice_cluster": "high",
            },
        ),
        (
            "no_voice_features",
            "中",
            1.8,
            1,
            None,
        ),
    ]

    for name, language_level, sentence_score, vocab_score, voice_features in cases:
        result = estimate_comprehension_with_voice(
            language_level=language_level,
            sentence_difficulty_score=sentence_score,
            specialized_vocab_difficulty=vocab_score,
            voice_features=voice_features,
        )
        print(f"\n[TEST CASE] {name}")
        print_voice_contributions(result)


AUDIO_EXTENSIONS = {".wav", ".aiff", ".aif", ".flac"}
FILLER_PATTERNS = [
    "えー", "ええ", "えっと", "えーっと", "あの", "あのー", "その", "そのー",
    "まあ", "なんか", "こう", "うーん", "んー", "え", "あ",
]
LONG_SILENCE_SEC = 1.0
SILENCE_FRAME_MS = 30
SILENCE_RMS_THRESHOLD = 0.015
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE") or None
_whisper_model = None


def get_arg_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    idx = sys.argv.index(flag)
    if idx + 1 >= len(sys.argv):
        return None
    return sys.argv[idx + 1]


def collect_audio_files() -> list[Path]:
    audio_file = get_arg_value("--audio-file") or os.getenv("AUDIO_INPUT_FILE", "").strip()
    audio_dir = get_arg_value("--audio-dir") or os.getenv("AUDIO_INPUT_DIR", "").strip()

    if audio_file:
        path = Path(audio_file).expanduser()
        return [path] if path.exists() else []

    if not audio_dir:
        return []

    root = Path(audio_dir).expanduser()
    if not root.exists():
        print(f"⚠️ 音声フォルダが見つかりません: {root}")
        return []

    return sorted(
        path for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def ensure_imageio_ffmpeg_on_path():
    """
    システムにffmpegが無い環境でも、imageio-ffmpeg同梱のffmpegをWhisperから使えるようにする。
    """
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
            # symlinkが使えない環境では、実体のあるディレクトリだけPATHに追加する。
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
            "Whisperが見つかりません。rakuten-envで `pip install openai-whisper imageio-ffmpeg` を実行してください。"
        ) from e

    print(f"[Whisper] loading model: {WHISPER_MODEL_NAME}")
    if WHISPER_DEVICE:
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME, device=WHISPER_DEVICE)
    else:
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    return _whisper_model


def transcribe_audio_file(audio_path: Path) -> str:
    """
    Whisperで音声ファイルを日本語文字起こしする。
    初回実行時にWhisperモデルが未キャッシュの場合はモデルのダウンロードが発生する。
    """
    model = get_whisper_model()
    use_fp16 = False
    if WHISPER_DEVICE and WHISPER_DEVICE != "cpu":
        use_fp16 = True
    elif not WHISPER_DEVICE:
        try:
            use_fp16 = bool(torch.cuda.is_available())
        except Exception:
            use_fp16 = False

    result = model.transcribe(
        str(audio_path),
        language="ja",
        task="transcribe",
        fp16=use_fp16,
    )
    text = str(result.get("text", "")).strip()
    if not text:
        print(f"⚠️ Whisperの文字起こし結果が空でした: {audio_path}")
    return text


def read_wav_mono_samples(audio_path: Path) -> tuple[list[float], int]:
    import wave
    import struct

    with wave.open(str(audio_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frame_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 1:
        fmt = f"{len(frames)}B"
        raw = [(value - 128) / 128.0 for value in struct.unpack(fmt, frames)]
    elif sample_width == 2:
        count = len(frames) // 2
        fmt = f"{count}h"
        raw = [value / 32768.0 for value in struct.unpack(fmt, frames)]
    elif sample_width == 4:
        count = len(frames) // 4
        fmt = f"{count}i"
        raw = [value / 2147483648.0 for value in struct.unpack(fmt, frames)]
    else:
        raise ValueError(f"unsupported wav sample width: {sample_width}")

    if channels <= 1:
        return raw, frame_rate

    mono = []
    for i in range(0, len(raw), channels):
        mono.append(sum(raw[i:i + channels]) / channels)
    return mono, frame_rate


def estimate_silence_features(audio_path: Path) -> dict:
    if audio_path.suffix.lower() != ".wav":
        return {
            "duration_sec": 0.0,
            "silence_rate": 0.0,
            "long_silence_count": 0,
            "silence_note": "silence analysis supports wav only",
        }

    try:
        samples, sample_rate = read_wav_mono_samples(audio_path)
    except Exception as e:
        return {
            "duration_sec": 0.0,
            "silence_rate": 0.0,
            "long_silence_count": 0,
            "silence_note": f"silence analysis failed: {e}",
        }

    if not samples or sample_rate <= 0:
        return {"duration_sec": 0.0, "silence_rate": 0.0, "long_silence_count": 0}

    frame_size = max(1, int(sample_rate * SILENCE_FRAME_MS / 1000))
    silent_frames = 0
    total_frames = 0
    long_silence_count = 0
    current_silent_sec = 0.0
    frame_sec = frame_size / sample_rate

    for start in range(0, len(samples), frame_size):
        frame = samples[start:start + frame_size]
        if not frame:
            continue
        rms = (sum(sample * sample for sample in frame) / len(frame)) ** 0.5
        is_silent = rms < SILENCE_RMS_THRESHOLD
        total_frames += 1
        if is_silent:
            silent_frames += 1
            current_silent_sec += frame_sec
        else:
            if current_silent_sec >= LONG_SILENCE_SEC:
                long_silence_count += 1
            current_silent_sec = 0.0

    if current_silent_sec >= LONG_SILENCE_SEC:
        long_silence_count += 1

    duration_sec = len(samples) / sample_rate
    silence_rate = silent_frames / total_frames if total_frames else 0.0
    return {
        "duration_sec": duration_sec,
        "silence_rate": silence_rate,
        "long_silence_count": long_silence_count,
    }


def count_fillers(text: str) -> int:
    return sum(text.count(pattern) for pattern in FILLER_PATTERNS)


def count_repetitions(tokens: list[str]) -> int:
    count = 0
    previous = None
    for token in tokens:
        if token and token == previous:
            count += 1
        previous = token
    return count


def tokenize_for_audio_text(text: str) -> list[str]:
    tokens = re.split(r"[、。・,\.\s/()［］\[\]{}<>「」『』【】…!:;?？]+", text)
    return [token for token in tokens if token]


def count_prolongations(text: str) -> int:
    return len(re.findall(r"[ぁ-んァ-ン一-龥]*[ー〜～]{1,}", text))


def count_blocks(text: str) -> int:
    # 「っ」「ッ」の連続や、同じ仮名の詰まりっぽい繰り返しを軽く数える。
    small_tsu = len(re.findall(r"[っッ]{1,}", text))
    repeated_kana = len(re.findall(r"([ぁ-んァ-ン])\1{1,}", text))
    return small_tsu + repeated_kana


def estimate_mora_count(text: str) -> int:
    # 厳密なモーラ解析ではなく、音声ペナルティ用の近似値。
    chars = re.findall(r"[ぁ-んァ-ンー一-龥]", text)
    return len(chars)


def assign_voice_cluster(features: dict) -> str:
    burden = 0
    if features.get("silence_rate", 0.0) >= 0.30:
        burden += 1
    if features.get("long_silence_count", 0) >= 2:
        burden += 1
    if features.get("filler_rate", 0.0) >= 0.10:
        burden += 1
    if features.get("repeat_count", 0) >= 2:
        burden += 1
    if features.get("mora_per_sec", 0.0) and features.get("mora_per_sec", 0.0) < 4.0:
        burden += 1

    if burden >= 3:
        return "high"
    if burden >= 1:
        return "middle"
    return "low"


def extract_voice_features_from_audio(audio_path: Path, transcript: str) -> dict:
    silence_features = estimate_silence_features(audio_path)
    tokens = tokenize_for_audio_text(transcript)
    duration_sec = silence_features.get("duration_sec", 0.0)
    mora_count = estimate_mora_count(transcript)
    filler_count = count_fillers(transcript)
    repeat_count = count_repetitions(tokens)
    prolongation_count = count_prolongations(transcript)
    block_count = count_blocks(transcript)
    disfluency_total_count = filler_count + prolongation_count + block_count

    features = {
        "audio_path": str(audio_path),
        "transcript": transcript,
        "duration_sec": duration_sec,
        "repeat_count": repeat_count,
        "silence_rate": silence_features.get("silence_rate", 0.0),
        "long_silence_count": silence_features.get("long_silence_count", 0),
        "filler_count": filler_count,
        "filler_rate": filler_count / max(1, len(tokens)),
        "disfluency_total_count": disfluency_total_count,
        "mora_per_sec": mora_count / duration_sec if duration_sec > 0 else 0.0,
        "prolongation_count": prolongation_count,
        "block_count": block_count,
    }
    if "silence_note" in silence_features:
        features["silence_note"] = silence_features["silence_note"]
    features["voice_cluster"] = assign_voice_cluster(features)
    return features


def iter_audio_inputs(audio_files: list[Path]):
    for audio_path in audio_files:
        print(f"\n🎙️ 音声ファイル処理: {audio_path}")
        transcript = transcribe_audio_file(audio_path).strip()
        if not transcript:
            print("⚠️ 文字起こし結果が空のためスキップします。")
            continue
        voice_features = extract_voice_features_from_audio(audio_path, transcript)
        print(f"📝 文字起こし: {transcript}")
        print(f"🔊 音声特徴量: {json.dumps(voice_features, ensure_ascii=False)}")
        yield transcript, voice_features


def save_used_chunks(
    query: str,
    clarified_query: str,
    results,          # [(content, score, meta), ...] フィルタ後の上位
    top_chunks: list[str],
    context_chunks: list[str],
    extra_meta_text: str = "",
):
    """
    応答生成に用いたチャンクをテキストで保存する。
    - results        : 類似度フィルタ後に残った上位チャンク（content, score, metadata）
    - top_chunks     : 上位N件の本文（重複なし）
    - context_chunks : 上位N + 同metadata_idの追加チャンクを合成した最終コンテキスト
    - extra_meta_text: 画面にも出している meta_info（任意）
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_q = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", "_", query).strip("_")
    safe_q = (safe_q[:30] or "query")
    fname = os.path.join(CHUNK_LOG_DIR, f"{ts}_{safe_q}.txt")

    try:
        with open(fname, "w", encoding="utf-8") as f:
            f.write("# ==== RAG Used Chunks Log ====\n")
            f.write(f"# Timestamp : {ts}\n")
            f.write(f"# Query     : {query}\n")
            f.write(f"# Clarified : {clarified_query}\n\n")
            if extra_meta_text:
                f.write("## Meta Info\n")
                f.write(extra_meta_text.strip() + "\n\n")

            f.write("## Top Chunks (after threshold)\n")
            for i, (content, score, meta) in enumerate(results, start=1):
                mid = meta.get("metadata_id", "")
                src = meta.get("source", "")
                dom = meta.get("domain", "")
                lvl = meta.get("level", "")
                f.write(
                    f"\n--- Top {i} | score={score:.3f} "
                    f"| metadata_id={mid} | source={src} "
                    f"| domain={dom} | level={lvl}\n"
                )
                f.write(content.rstrip() + "\n")

            f.write("\n\n## Final Context (top + related)\n")
            for i, c in enumerate(context_chunks, start=1):
                f.write(f"\n[{i}]\n{c.rstrip()}\n")

        print(f"📝 チャンクを保存しました: {fname}")
    except Exception as e:
        print(f"⚠️ チャンク保存に失敗: {e}")


def estimate_sentence_difficulty(text: str, embedder, top_k: int = 5) -> float:
    vec = embedder.encode(text)

    conn = psycopg2.connect(PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT difficulty FROM sentence_difficulty
        WHERE vector IS NOT NULL
        ORDER BY vector <-> %s::vector
        LIMIT %s;
        """,
        (vec_literal(vec), top_k),
    )
    results = cur.fetchall()
    cur.close()
    conn.close()

    if not results:
        print("⚠️ 類似文が見つかりませんでした。")
        return 0.0

    avg = sum([row[0] for row in results]) / len(results)
    print(f" 入力文難易度（類似文から推定）: {avg:.2f}")
    return avg


# --- ragdb_hier を直接叩く階層RAG用検索 -----------------


def search_similar_hier(embedding, top_k: int = 10):
    """
    ragdb_hier.documents + metadata を使った類似チャンク検索。
    返り値: [(content, similarity, meta_dict), ...]
    meta_dict には domain / level も含める。
    """
    try:
        conn = psycopg2.connect(HIER_RAG_CONNECTION_STRING)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT
                d.content,
                d.embedding,
                d.domain,
                d.level,
                m.id,
                m.title,
                m.author,
                m.affiliation,
                m.publication_date
            FROM documents d
            JOIN metadata m ON d.metadata_id = m.id;
            """
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ DB検索エラー(search_similar_hier): {e}")
        return []

    results = []
    query_tensor = torch.tensor(embedding, device="cpu").unsqueeze(0)

    for content, emb, domain, level, mid, title, author, affiliation, pub_date in rows:
        # pgvector(vector) 型は Python 側では "[0.1, 0.2, ...]" の文字列で返ってくる想定
        if isinstance(emb, str):
            emb_tensor = torch.tensor(eval(emb), device="cpu").unsqueeze(0)
        else:
            # すでに list / tuple ならそのまま
            emb_tensor = torch.tensor(emb, device="cpu").unsqueeze(0)

        sim = F.cosine_similarity(query_tensor, emb_tensor).item()
        meta = {
            "metadata_id": mid,
            "title": title,
            "author": author,
            "affiliation": affiliation,
            "publication_date": pub_date,
            "domain": domain,
            "level": level,
        }
        results.append((content, sim, meta))

    # 類似度の高い順にソートして上位 top_k を返す
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def get_chunks_by_metadata_id_hier(metadata_id: int):
    """
    ragdb_hier.documents から、指定 metadata_id の全チャンク本文を返す。
    """
    try:
        conn = psycopg2.connect(HIER_RAG_CONNECTION_STRING)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT content
            FROM documents
            WHERE metadata_id = %s
            ORDER BY id;
            """,
            (metadata_id,),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [r[0] for r in rows]
    except Exception as e:
        print(f"❌ DB検索エラー(get_chunks_by_metadata_id_hier): {e}")
        return []


def main():
    print("BASE_URL =", os.getenv("LOCAL_LLM_BASE_URL"))
    embedder = PlamoEmbedder()

    responder = GPTResponder(
        model_name="openai/gpt-oss-120b",
        max_tokens=512,
    )

    llm = GPTStateLLM(
        model_name="openai/gpt-oss-120b",
        max_tokens=256,
    )
    state_tracker = LDSTStateTracker(llm)
    prompter = Prompter("ldst_custom")
    last_comprehension_level = None

    audio_files = collect_audio_files()
    audio_iterator = iter_audio_inputs(audio_files) if audio_files else None

    if audio_files:
        print(f"音声ファイル入力モード: {len(audio_files)} 件")
        print("対応形式: wav/aiff/flac（無音率などの波形解析はwavのみ）")
    else:
        print("質問を入力してください（q で終了）")

    while True:
        current_voice_features = None
        if audio_iterator is not None:
            try:
                query, current_voice_features = next(audio_iterator)
            except StopIteration:
                print("音声ファイルの処理が完了しました。")
                break
        else:
            query = input("ユーザー > ")
            if query.strip().lower() == "q":
                break
            if not query.strip():
                print("⚠️ 入力が空です。もう一度入力してください。")
                continue
            if query.strip().lower() == "reset":
                state_tracker.clear()
                print("対話履歴をリセットしました。\n")
                continue

        # ▼ 全体処理の開始時間
        t_all_start = time.perf_counter()

        # 🔍 LDSTによる対話状態要約
        state_prompt = state_tracker.get_prompt(query)
        state_prompt_formatted = prompter.generate_prompt(
            instruction=(
                "以下の対話履歴と現在の発話から、ユーザーの目的、興味、理解状況などを"
                "自然言語で簡潔に要約してください。"
            ),
            input=state_prompt,
        )
        state_summary = llm.generate_state(state_prompt_formatted)
        print(f"LDST状態予測:\n{state_summary}")

        # 🔄 曖昧な質問を明確化（GPTで再構成）
        clarified_query_prompt = (
            f"直前までの対話内容:\n{state_summary}\n\n"
            f"現在のユーザーの質問:\n「{query}」\n\n"
            "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
            "明確な質問を1文だけ出力してください。"
        )
        clarified_query = llm.generate_state(clarified_query_prompt).strip()
        print(f" 明確化された検索クエリ: {clarified_query}")


        # 🧠 入力文そのものの難易度
        sentence_difficulty_score = estimate_sentence_difficulty(query, embedder)
        print(f"【入力文の難易度（ベクトル類似）】: {sentence_difficulty_score:.2f}")

        # 専門用語難易度
        ner_terms = extract_named_entities(query)
        specialized_vocab_difficulty = get_specialized_difficulty_for_terms(
            ner_terms, embedder
        )
        print(f"【専門語彙難易度】: {specialized_vocab_difficulty} 対象語: {ner_terms}")



        # 🔎 理解度分類用プロンプト
                # 🔎 理解度分類用プロンプト（文章難易度＋専門用語難易度のみ使用）
        difficulty_info = (
            f"文章難易度スコア（1〜3で高いほど難しい）: {sentence_difficulty_score:.2f}\n"
            f"専門語彙難易度（該当なしは0 / 1〜3で高いほど難しい）: {specialized_vocab_difficulty}\n"
        )
        difficulty_prompt = (
            f"{difficulty_info}\n\n"
            "以下のスコアは「ユーザーが入力した文章や用語の難しさ」を表しています。\n"
            "文章難易度スコアと専門語彙難易度だけを用いて、ユーザーの理解度を推定してください。\n"
            "\n"
            "・理解度: 低 → 文章難易度スコアが 1.5 以下 かつ 専門語彙難易度 = 0以上1以下\n"
            "            易しい表現のみを用いていると考えられる場合。\n"
            "・理解度: 高 → 文章難易度スコアが 2.4 より大きい、 または専門かつ語彙難易度が 2 以上\n"
            "            難しい文や専門用語を多く用いていると考えられる場合。\n"
            "・理解度: 中 → 上記「低」「高」に当てはまらない中間的なケース。\n"
            "\n"
            "文章難易度と専門語彙難易度は6:4で加重平均し、0~1なら低、1~2なら中、2~3なら高"
            "文章難易度スコアを専門語彙難易度よりやや重めに考慮しつつ、総合的に判断してください。\n"
            "出力は「理解度: 低/中/高」の1行のみ。"
        )


        difficulty_classification = llm.generate_state(difficulty_prompt).strip()
        print(f"理解度推定による理解度分類結果 → {difficulty_classification}")


        # ★単体理解度推定（LDSTは使わない）
        comprehension_level = estimate_comprehension_single_turn_llm(
            llm=llm,
            query=query,
            sentence_difficulty_score=sentence_difficulty_score,
            specialized_vocab_difficulty=specialized_vocab_difficulty,
        )
        print(f"GPTのみ: {comprehension_level}")

        match = re.search(r"理解度\s*[:：]?\s*(低|中|高)", difficulty_classification)
        if match:
            language_comprehension_level = match.group(1)
        else:
            language_comprehension_level = "中"

        voice_features = current_voice_features or load_voice_features_for_turn()
        multimodal_assessment = estimate_comprehension_with_voice(
            language_level=language_comprehension_level,
            sentence_difficulty_score=sentence_difficulty_score,
            specialized_vocab_difficulty=specialized_vocab_difficulty,
            voice_features=voice_features,
        )
        print_voice_contributions(multimodal_assessment)

        comprehension_level = multimodal_assessment["final_level"]
        last_comprehension_level = comprehension_level

        style_instruction = {
            "低": (
                "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。"
                "丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。"
                "例えやたとえ話を使って、自然な会話になるように意識してください。"
            ),
            "中": (
                "専門用語を使う際は必ず軽い説明を加えたうえで、"
                "簡潔にわかりやすさを重視した説明を行ってください。"
                "論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください"
            ),
            "高": (
                "専門家を想定。論文の記述をもとに、専門的かつ論理的な表現で詳細に解説する。"
            ),
        }[comprehension_level]

        # 🔐 LDST状態 + 理解度をログ
        with open(
            os.path.join(STATE_LOG_DIR, "state_log.txt"),
            "a",
            encoding="utf-8",
        ) as log_file:
            log_file.write(
                f"ユーザー: {query}\n"
                f"状態: {state_summary}\n"
                f"Clarified: {clarified_query}\n"
                f"理解度分類: {comprehension_level}\n"
                f"言語理解度分類: {language_comprehension_level}\n"
                f"言語スコア: {multimodal_assessment['language_score']:.2f}\n"
                f"音声ペナルティ: {multimodal_assessment['voice_penalty']:.2f}\n"
                f"最終スコア: {multimodal_assessment['final_score']:.2f}\n"
            )

        # --- 階層RAG 検索 -------------------------
        query_embedding = embedder.encode(clarified_query)
        # 生RAG候補を少なめに取得
        raw_results = search_similar_hier(query_embedding, top_k=10)

        # 閾値フィルタ + 上位MAX_RESULTS
        results = [
            (c, s, m) for (c, s, m) in raw_results if s >= SIMILARITY_THRESHOLD
        ][:MAX_RESULTS]

        fixed_domain = None
        hier_info_text = ""

        if results:
            print("✅ 閾値通過チャンク:")
            for i, (content, score, meta) in enumerate(results, start=1):
                print(f"{i}. {content[:100]}...（類似度: {score:.2f}）\n")

            # --- 上位3チャンクの domain / level を集計 ---
            top_meta = [m for _, _, m in results[:3]]
            domains = [m.get("domain") for m in top_meta]
            levels = [m.get("level") for m in top_meta]

            # domain 集計（Noneは除く）
            valid_domains = [d for d in domains if d]
            if valid_domains:
                freq = Counter(valid_domains)
                best_count = max(freq.values())
                candidates = [d for d, c in freq.items() if c == best_count]
                top1_domain = domains[0]
                if len(candidates) == 1:
                    fixed_domain = candidates[0]
                else:
                    fixed_domain = (
                        top1_domain if top1_domain in candidates else candidates[0]
                    )

            # 表示用テキスト
            hier_lines = ["階層情報（上位チャンク）:"]
            for i, (dom, lvl) in enumerate(zip(domains, levels), start=1):
                hier_lines.append(f"  Top{i}: domain={dom}, level={lvl}")
            if fixed_domain:
                hier_lines.append(f"  → 選択されたdomain: {fixed_domain}")
            else:
                hier_lines.append("  → 選択されたdomain: (決定不可)")

            hier_info_text = "\n".join(hier_lines)
            print(hier_info_text)

            # state_log にも書いておく
            with open(
                os.path.join(STATE_LOG_DIR, "state_log.txt"),
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write(hier_info_text + "\n\n")

            # メタ情報（従来 + 階層情報）
            metadata = results[0][2]
            meta_info = "\n".join(f"{k}: {v}" for k, v in metadata.items())
            meta_info += f"\n文難易度スコア: {sentence_difficulty_score:.2f}"
            meta_info += f"\n専門語彙難易度: {specialized_vocab_difficulty}"
            meta_info += f"\n理解度分類: {comprehension_level}"
            meta_info += f"\n言語理解度分類: {language_comprehension_level}"
            meta_info += f"\n言語スコア: {multimodal_assessment['language_score']:.2f}"
            meta_info += f"\n音声ペナルティ: {multimodal_assessment['voice_penalty']:.2f}"
            meta_info += f"\n最終スコア: {multimodal_assessment['final_score']:.2f}"
            if fixed_domain:
                meta_info += f"\nRAG推定分野(domain): {fixed_domain}"
            meta_info += f"\n\n{hier_info_text}"

            print("メタデータ:")
            for k, v in metadata.items():
                print(f"  {k}: {v}")

            # 上位チャンク + 同一metadata_idのチャンクを取得
            top_chunks = [content for content, _, _ in results]

            related_chunks = []
            used_metadata_ids = set()
            for _, _, meta in results:
                mid = meta["metadata_id"]
                if mid not in used_metadata_ids:
                    all_chunks = get_chunks_by_metadata_id_hier(mid)
                    other_chunks = [c for c in all_chunks if c not in top_chunks]
                    related_chunks.extend(other_chunks)
                    used_metadata_ids.add(mid)

            # 合成チャンク（上位3 + 補足3件まで）
            context_chunks = top_chunks + related_chunks[:3]

            context = "\n".join(context_chunks)
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"

            save_used_chunks(
                query=query,
                clarified_query=clarified_query,
                results=results,
                top_chunks=top_chunks,
                context_chunks=context_chunks,
                extra_meta_text=meta_info,
            )
            response = responder.generate(context, clarified_query, meta_info)

        else:
            print("❌ 関連情報が見つかりませんでした。")
            context = f"【ユーザー状態】\n{state_summary}"
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"
            response = responder.generate(context, query)

            with open(
                os.path.join(STATE_LOG_DIR, "state_log.txt"),
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write("階層情報（上位チャンクなし）\n\n")

        
        state_tracker.add_turn(query, response)
        print(f"アシスタント > {response}\n")


        t_all_end = time.perf_counter()
        elapsed_all = t_all_end - t_all_start
        print(f"[TIME] total turn: {elapsed_all:.3f} sec")


if __name__ == "__main__":
    if "--test-voice" in sys.argv:
        run_voice_feature_tests()
    else:
        main()
