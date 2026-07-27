#!/usr/bin/env python3
"""audio_inputs 内の音声を日本語で文字起こしし、CSV に保存する。"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

try:
    from faster_whisper import WhisperModel
except ImportError as exc:
    raise SystemExit(
        "faster-whisper が必要です。次のコマンドでインストールしてください:\n"
        "  python3 -m pip install faster-whisper"
    ) from exc

AUDIO_EXTENSIONS = {
    ".aac", ".flac", ".m4a", ".mp3", ".mp4", ".ogg", ".opus",
    ".wav", ".webm", ".wma",
}

# Whisper が「あのー」などを不要語として落としにくくするための文脈。
VERBATIM_PROMPT = (
    "これは日本語の発話を一字一句そのまま記録する文字起こしです。"
    "「えー」「えっと」「あの」「うーん」「まあ」などのフィラー、"
    "言いよどみ、言い直し、語尾や母音を伸ばした話し方も、"
    "実際に聞こえたとおり省略せず記録します。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="フォルダ内の音声ファイルを日本語で文字起こししてCSVへ保存します。"
    )
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(__file__).resolve().parent / "audio_inputs",
        help="音声ファイルのフォルダ（既定: スクリプトと同じ場所のaudio_inputs）",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "transcriptions.csv",
        help="出力CSV（既定: transcriptions.csv）",
    )
    parser.add_argument("--model", default="large-v3", help="Whisperモデル名（既定: large-v3）")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="実行デバイス（既定: auto）",
    )
    parser.add_argument(
        "--compute-type", default="default",
        help="計算精度。例: default, int8, float16（既定: default）",
    )
    return parser.parse_args()


def find_audio_files(input_dir: Path) -> list[Path]:
    return sorted(
        (path for path in input_dir.iterdir()
         if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS),
        key=lambda path: path.name.casefold(),
    )


def transcribe(model: WhisperModel, audio_path: Path) -> str:
    segments, _ = model.transcribe(
        str(audio_path),
        language="ja",          # 自動判定を使わず、必ず日本語として認識
        task="transcribe",      # 英語などへの翻訳は行わない
        beam_size=5,
        initial_prompt=VERBATIM_PROMPT,
        condition_on_previous_text=True,
        vad_filter=False,       # 短いフィラーを無音として除去しない
        word_timestamps=False,
    )
    # 内部の長音等を保つため、空白除去はテキスト全体の両端だけにする。
    return "".join(segment.text for segment in segments).strip()


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_path = args.output.resolve()

    if not input_dir.is_dir():
        print(f"エラー: 入力フォルダがありません: {input_dir}", file=sys.stderr)
        return 1

    audio_files = find_audio_files(input_dir)
    if not audio_files:
        print(f"エラー: 音声ファイルがありません: {input_dir}", file=sys.stderr)
        return 1

    print(f"モデルを読み込んでいます: {args.model}")
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=max(1, (os.cpu_count() or 4) // 2),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig は日本語版Excelでも文字化けしにくい。
    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("ファイル名", "文字起こし"))

        for index, audio_path in enumerate(audio_files, start=1):
            print(f"[{index}/{len(audio_files)}] {audio_path.name}")
            try:
                text = transcribe(model, audio_path)
            except Exception as exc:
                print(
                    f"エラー: {audio_path.name} の文字起こしに失敗しました: {exc}",
                    file=sys.stderr,
                )
                return 1
            writer.writerow((audio_path.name, text))
            csv_file.flush()

    print(f"完了: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
