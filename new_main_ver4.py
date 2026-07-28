# ▶️ main_level.py 最新2/24
# - ragdb_hier を使った階層型RAG版（domain / level 付き）
# - 理解度推定ロジックは main_query2.py とほぼ同じ

from embedding_utils import PlamoEmbedder
from gpt_state_generator_oss import GPTStateLLM
from response_generator_oss import GPTResponder
from specialized_utils import (
    extract_named_entities,
    get_specialized_difficulty_for_terms,
    vec_literal,
)

import os
import re
import argparse
import csv
import pickle
import psycopg2
import datetime
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import time

from dotenv import load_dotenv
from pathlib import Path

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

# 理解度推定に使う3項目の重み。後からここだけで調整できる。
DIFFICULTY_WEIGHTS = {"sentence": 5.0, "specialized_vocab": 3.0, "audio": 2.0}
AUDIO_LABEL_TO_SCORE = {"低": 1.0, "中": 2.0, "高": 3.0}
AUDIO_MODEL_PATH = Path(__file__).parent / "audio_model.pkl"
AUDIO_SCALER_PATH = Path(__file__).parent / "audio_scaler.pkl"
DEFAULT_AUDIO_INPUT_DIR = Path(__file__).parent / "audio_inputs"
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE") or None
COMPREHENSION_COMPARISON_CSV = (
    Path(__file__).parent / "audio_comprehension_comparison_results.csv"
)
COMPREHENSION_SCORE_CSV = Path(__file__).parent / "理解度スコア.csv"
AUDIO_FEATURE_NAMES = [
    "mean__MFCC7_標準偏差",
    "mean__0.5秒超ポーズ数",
    "mean__MFCC11_最小",
    "mean__MFCC6_標準偏差",
    "mean__沈黙時間割合",
    "mean__最初の発話開始位置割合",
    "mean__発話時間割合",
]
AUDIO_FEATURE_MAPPING = {
    "mean__MFCC7_標準偏差": "mfcc_7_std",
    "mean__0.5秒超ポーズ数": "num_long_pauses_over_0_5s",
    "mean__MFCC11_最小": "mfcc_11_min",
    "mean__MFCC6_標準偏差": "mfcc_6_std",
    "mean__沈黙時間割合": "silence_ratio",
    "mean__最初の発話開始位置割合": "first_speech_start_ratio",
    "mean__発話時間割合": "speech_ratio",
}
_audio_model = None
_audio_scaler = None
_whisper_model = None


def prepare_transcripts_from_comprehension_score_csv(
    audio_path: str | Path | None,
    audio_dir: str | Path,
    csv_path: str | Path = COMPREHENSION_SCORE_CSV,
) -> tuple[int, int, int]:
    """理解度スコア.csvを更新し、音声と同名の文字起こし.txtを生成する。"""
    csv_file = Path(csv_path)
    if not csv_file.is_file():
        print(f"⚠️ 理解度スコアCSVが見つかりません: {csv_file}")
        return 0, 0, 0

    raw = csv_file.read_bytes()
    encoding = "utf-8-sig"
    try:
        decoded = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp932"
        decoded = raw.decode(encoding)

    reader = csv.DictReader(decoded.splitlines())
    required_columns = {
        "ファイル名", "文字起こし", "点数によるラベル",
        "サイトによるラベル", "一致が否か",
    }
    if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
        missing = required_columns.difference(reader.fieldnames or [])
        raise ValueError(
            "理解度スコア.csvに必要な列がありません: "
            + ", ".join(sorted(missing))
        )

    rows = list(reader)
    matches = 0
    mismatches = 0
    for row in rows:
        score_label = row["点数によるラベル"].strip()
        site_label = row["サイトによるラベル"].strip()
        is_match = bool(score_label and site_label and score_label == site_label)
        row["一致が否か"] = "〇" if is_match else "×"
        matches += int(is_match)
        mismatches += int(not is_match)

    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_file.write_bytes(output.getvalue().encode(encoding))

    if audio_path:
        target_audio_files = [Path(audio_path).expanduser()]
    else:
        target_dir = Path(audio_dir).expanduser()
        target_audio_files = [
            path for path in target_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        ] if target_dir.is_dir() else []

    row_by_filename = {row["ファイル名"].strip(): row for row in rows}
    transcript_count = 0
    for target_audio in target_audio_files:
        row = row_by_filename.get(target_audio.name)
        if row is None:
            continue
        transcript = row["文字起こし"].strip()
        if not transcript:
            continue
        target_audio.with_suffix(".txt").write_text(transcript, encoding="utf-8")
        transcript_count += 1

    print(
        "📄 理解度スコア.csvを反映しました: "
        f"文字起こし.txt={transcript_count}件, 一致=〇 {matches}件, 不一致=× {mismatches}件"
    )
    return transcript_count, matches, mismatches


def collect_audio_files(
    audio_path: str | Path | None,
    audio_dir: str | Path,
) -> list[Path]:
    """明示された1ファイル、またはフォルダ内の全音声を処理順で返す。"""
    if audio_path:
        path = Path(audio_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"音声ファイルが見つかりません: {path}")
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"未対応の音声形式です: {path.suffix}")
        return [path]

    directory = Path(audio_dir).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"音声フォルダが見つかりません: {directory}")
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        ),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )


def load_sidecar_transcript(audio_path: Path) -> str:
    """音声と同名の.txtがあれば、Whisperより優先して読み込む。"""
    transcript_path = audio_path.with_suffix(".txt")
    if not transcript_path.is_file():
        return ""
    return transcript_path.read_text(encoding="utf-8-sig").strip()


def ensure_imageio_ffmpeg_on_path() -> None:
    """imageio-ffmpeg同梱のffmpegをWhisperから利用可能にする。"""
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
    if str(link_dir) not in current_path.split(os.pathsep):
        os.environ["PATH"] = str(link_dir) + os.pathsep + current_path


def get_whisper_model():
    """Whisperモデルを初回だけロードして再利用する。"""
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    ensure_imageio_ffmpeg_on_path()
    try:
        import whisper
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "Whisperが見つかりません。rakuten-envへopenai-whisperを導入してください。"
        ) from e

    print(f"[Whisper] loading model: {WHISPER_MODEL_NAME}")
    if WHISPER_DEVICE:
        _whisper_model = whisper.load_model(
            WHISPER_MODEL_NAME,
            device=WHISPER_DEVICE,
        )
    else:
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    return _whisper_model


def transcribe_audio_file(audio_path: Path) -> str:
    """同名.txt、またはWhisperを使って日本語音声を文字起こしする。"""
    sidecar_transcript = load_sidecar_transcript(audio_path)
    if sidecar_transcript:
        print(f"📝 同名テキストを読み込みました: {audio_path.with_suffix('.txt')}")
        return sidecar_transcript

    model = get_whisper_model()
    use_fp16 = WHISPER_DEVICE != "cpu" and bool(torch.cuda.is_available())
    result = model.transcribe(
        str(audio_path),
        language="ja",
        task="transcribe",
        fp16=use_fp16,
    )
    return str(result.get("text", "")).strip()


def save_comprehension_comparison_csv(
    query: str,
    audio_path: str | Path | None,
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: int,
    audio_score: str,
    weighted_difficulty_score: float,
    text_only_level: str,
    audio_aware_level: str,
    audio_aware_raw_output: str,
) -> None:
    """テキストのみと音声込みの理解度推定結果を1ターン1行で追記する。"""
    fieldnames = [
        "timestamp",
        "query",
        "audio_path",
        "sentence_difficulty_score",
        "specialized_vocab_difficulty",
        "audio_score",
        "weighted_difficulty_score",
        "text_only_comprehension",
        "audio_aware_comprehension",
        "results_match",
        "audio_aware_raw_output",
    ]
    row = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "query": query,
        "audio_path": str(audio_path or ""),
        "sentence_difficulty_score": f"{sentence_difficulty_score:.6f}",
        "specialized_vocab_difficulty": specialized_vocab_difficulty,
        "audio_score": audio_score,
        "weighted_difficulty_score": f"{weighted_difficulty_score:.6f}",
        "text_only_comprehension": text_only_level,
        "audio_aware_comprehension": audio_aware_level,
        "results_match": text_only_level == audio_aware_level,
        "audio_aware_raw_output": audio_aware_raw_output,
    }

    try:
        needs_header = (
            not COMPREHENSION_COMPARISON_CSV.exists()
            or COMPREHENSION_COMPARISON_CSV.stat().st_size == 0
        )
        with COMPREHENSION_COMPARISON_CSV.open(
            "a", encoding="utf-8-sig", newline=""
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if needs_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"📊 理解度推定比較をCSVに保存しました: {COMPREHENSION_COMPARISON_CSV}")
    except Exception as e:
        # CSV保存失敗で対話システム全体を停止させない。
        print(f"⚠️ 理解度推定比較CSVの保存に失敗しました: {e}")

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


def estimate_audio_score(audio_path: str | Path | None) -> str:
    """音声から理解度（低/中/高）を推定し、失敗時は「中」を返す。"""
    global _audio_model, _audio_scaler

    try:
        if not audio_path:
            print("⚠️ 音声ファイル未指定のため、音声推定結果は「中」を使用します。")
            return "中"

        path = Path(audio_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"音声ファイルが見つかりません: {path}")

        if _audio_model is None or _audio_scaler is None:
            with AUDIO_MODEL_PATH.open("rb") as model_file:
                _audio_model = pickle.load(model_file)
            with AUDIO_SCALER_PATH.open("rb") as scaler_file:
                _audio_scaler = pickle.load(scaler_file)

        # 音声を使わない既存フローでは依存ライブラリを要求しないよう遅延importする。
        from feature_utils import extract_audio_features

        extracted = extract_audio_features(path)
        values = np.asarray(
            [[extracted[AUDIO_FEATURE_MAPPING[name]] for name in AUDIO_FEATURE_NAMES]],
            dtype=float,
        )
        if not np.isfinite(values).all():
            raise ValueError("抽出した7特徴量に欠損または無限値があります")

        scaled = _audio_scaler.transform(values)
        prediction = str(_audio_model.predict(scaled)[0])
        if prediction not in AUDIO_LABEL_TO_SCORE:
            raise ValueError(f"分類器が未対応のラベルを返しました: {prediction}")
        print(f"【音声による理解度推定】: {prediction} ({path})")
        return prediction
    except Exception as e:
        print(f"⚠️ 音声理解度推定に失敗したため「中」を使用します: {e}")
        return "中"


def calculate_weighted_difficulty(
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: int,
    audio_score: str,
) -> float:
    """文章・専門語彙・音声を定数化した5:3:2の重みで統合する。"""
    total_weight = sum(DIFFICULTY_WEIGHTS.values())
    return (
        sentence_difficulty_score * DIFFICULTY_WEIGHTS["sentence"]
        + specialized_vocab_difficulty * DIFFICULTY_WEIGHTS["specialized_vocab"]
        + AUDIO_LABEL_TO_SCORE.get(audio_score, 2.0) * DIFFICULTY_WEIGHTS["audio"]
    ) / total_weight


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


def main(
    audio_path: str | None = None,
    audio_dir: str | Path = DEFAULT_AUDIO_INPUT_DIR,
    enable_llm_response: bool = True,
):
    print("BASE_URL =", os.getenv("LOCAL_LLM_BASE_URL"))
    try:
        prepare_transcripts_from_comprehension_score_csv(audio_path, audio_dir)
    except (OSError, UnicodeError, ValueError) as e:
        print(f"⚠️ 理解度スコア.csvの反映に失敗しました: {e}")

    embedder = PlamoEmbedder()

    responder = None
    if enable_llm_response:
        responder = GPTResponder(
            model_name="openai/gpt-oss-120b",
            max_tokens=512,
        )

    llm = GPTStateLLM(
        model_name="openai/gpt-oss-120b",
        max_tokens=256,
    )

    print(f"LLMによる最終応答: {'あり' if enable_llm_response else 'なし'}")
    try:
        audio_files = collect_audio_files(audio_path, audio_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"❌ {e}")
        return
    if not audio_files:
        print("⚠️ 処理対象の音声ファイルがありません。")
        return
    print(f"処理対象音声: {len(audio_files)}件")

    # 各音声を完全に独立して処理し、前ターンの状態や応答は使用しない。
    for turn_audio_path in audio_files:
        print(f"\n🎙️ 音声ファイル処理: {turn_audio_path}")
        t_all_start = time.perf_counter()
        try:
            query = transcribe_audio_file(turn_audio_path)
        except Exception as e:
            print(f"⚠️ 文字起こしに失敗したため、この音声をスキップします: {e}")
            continue
        if not query:
            print("⚠️ 文字起こし結果が空のため、この音声をスキップします。")
            continue
        print(f"📝 質問テキスト（音声文字起こし）: {query}")

        # 対話履歴も質問の再構成も行わず、文字起こしをそのまま使用する。
        clarified_query = query


        # 🧠 入力文そのものの難易度
        sentence_difficulty_score = estimate_sentence_difficulty(query, embedder)
        print(f"【入力文の難易度（ベクトル類似）】: {sentence_difficulty_score:.2f}")

        # 専門用語難易度
        ner_terms = extract_named_entities(query)
        specialized_vocab_difficulty = get_specialized_difficulty_for_terms(
            ner_terms, embedder
        )
        print(f"【専門語彙難易度】: {specialized_vocab_difficulty} 対象語: {ner_terms}")

        audio_score = estimate_audio_score(turn_audio_path)
        weighted_difficulty_score = calculate_weighted_difficulty(
            sentence_difficulty_score,
            specialized_vocab_difficulty,
            audio_score,
        )
        print(
            "【3項目の加重難易度（文章:専門語彙:音声 = "
            f"{DIFFICULTY_WEIGHTS['sentence']:.0f}:"
            f"{DIFFICULTY_WEIGHTS['specialized_vocab']:.0f}:"
            f"{DIFFICULTY_WEIGHTS['audio']:.0f}）】: {weighted_difficulty_score:.2f}"
        )



        # 🔎 理解度分類用プロンプト
        # 🔎 理解度分類用プロンプト（文章難易度＋専門用語難易度＋音声推定）
        difficulty_info = (
            f"文章難易度スコア（1〜3で高いほど難しい）: {sentence_difficulty_score:.2f}\n"
            f"専門語彙難易度（該当なしは0 / 1〜3で高いほど難しい）: {specialized_vocab_difficulty}\n"
            f"音声推定結果（低=1 / 中=2 / 高=3）: {audio_score}\n"
            f"3項目の加重難易度: {weighted_difficulty_score:.2f}\n"
        )
        difficulty_prompt = (
            f"{difficulty_info}\n\n"
            "以下のスコアは「ユーザーが入力した文章や用語の難しさ」を表しています。\n"
            "文章難易度スコア、専門語彙難易度、音声推定結果を用いて、ユーザーの理解度を推定してください。\n"
            "\n"
            "・理解度: 低 → 文章難易度スコアが 1.5 以下 かつ 専門語彙難易度 = 0以上1以下\n"
            "            易しい表現のみを用いていると考えられる場合。\n"
            "・理解度: 高 → 文章難易度スコアが 2.4 より大きい、 または専門かつ語彙難易度が 2 以上\n"
            "            難しい文や専門用語を多く用いていると考えられる場合。\n"
            "・理解度: 中 → 上記「低」「高」に当てはまらない中間的なケース。\n"
            "\n"
            "文章難易度:専門語彙難易度:音声推定結果を5:3:2で加重平均し、"
            "1.5未満なら低、1.5以上2.4以下なら中、2.4より大きければ高を目安にしてください。\n"
            "出力は「理解度: 低/中/高」の1行のみ。"
        )


        difficulty_classification = llm.generate_state(difficulty_prompt).strip()
        print(f"理解度推定による理解度分類結果 → {difficulty_classification}")


        # ★音声1件の文字起こしだけを使うテキスト理解度推定
        text_only_comprehension_level = estimate_comprehension_single_turn_llm(
            llm=llm,
            query=query,
            sentence_difficulty_score=sentence_difficulty_score,
            specialized_vocab_difficulty=specialized_vocab_difficulty,
        )
        print(f"テキストのみ: {text_only_comprehension_level}")

        match = re.search(r"理解度\s*[:]?\s*(低|中|高)", difficulty_classification)
        if match:
            comprehension_level = match.group(1)
        else:
            comprehension_level = "中"

        print(f"音声込み: {comprehension_level}")
        save_comprehension_comparison_csv(
            query=query,
            audio_path=turn_audio_path,
            sentence_difficulty_score=sentence_difficulty_score,
            specialized_vocab_difficulty=specialized_vocab_difficulty,
            audio_score=audio_score,
            weighted_difficulty_score=weighted_difficulty_score,
            text_only_level=text_only_comprehension_level,
            audio_aware_level=comprehension_level,
            audio_aware_raw_output=difficulty_classification,
        )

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

        # 🔐 音声単位の理解度をログ（対話履歴なし）
        with open(
            os.path.join(STATE_LOG_DIR, "state_log.txt"),
            "a",
            encoding="utf-8",
        ) as log_file:
            log_file.write(
                f"音声ファイル: {turn_audio_path or '(未指定)'}\n"
                f"音声文字起こし: {query}\n"
                "対話履歴: 使用なし\n"
                f"音声推定: {audio_score}\n"
                f"3項目加重難易度: {weighted_difficulty_score:.2f}\n"
                f"理解度分類: {comprehension_level}\n"
            )

        if not enable_llm_response:
            print("ℹ️ LLMによる最終応答は生成しません。理解度推定結果はCSVへ保存済みです。\n")
            elapsed_all = time.perf_counter() - t_all_start
            print(f"[TIME] total turn: {elapsed_all:.3f} sec")
            continue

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
            context = f"【音声文字起こし】\n{query}"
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

        
        print(f"アシスタント > {response}\n")


        t_all_end = time.perf_counter()
        elapsed_all = t_all_end - t_all_start
        print(f"[TIME] total turn: {elapsed_all:.3f} sec")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="音声文字起こし・理解度推定・階層RAGシステム")
    parser.add_argument(
        "--audio-path",
        help="処理する音声ファイル1件。指定時は--audio-dirより優先します。",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=DEFAULT_AUDIO_INPUT_DIR,
        help="未指定時に音声を自動選択するフォルダ（既定: audio_inputs）。",
    )
    parser.add_argument(
        "--llm-response",
        choices=("あり", "なし"),
        help="最終的なLLM応答を生成するか。省略時は起動時に選択します。",
    )
    args = parser.parse_args()
    llm_response = args.llm_response
    while llm_response not in ("あり", "なし"):
        llm_response = input(
            "LLMによる最終応答を生成しますか？ [あり/なし]（既定: あり） > "
        ).strip()
        if not llm_response:
            llm_response = "あり"
        elif llm_response not in ("あり", "なし"):
            print("⚠️ 「あり」または「なし」を入力してください。")
    main(
        audio_path=args.audio_path,
        audio_dir=args.audio_dir,
        enable_llm_response=llm_response == "あり",
    )
