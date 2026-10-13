#!/usr/bin/env python3
"""audiofile/*.wav を日本語で文字起こしし、transcripts/*.txt に保存する。"""

import argparse
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="large-v3", help="Whisperモデル名（既定: large-v3）")
    parser.add_argument("--overwrite", action="store_true", help="既存のTXTを再作成する")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    files = sorted((base / "audiofile").glob("*.wav"))
    if not files:
        parser.exit(1, f"音声ファイルがありません: {base / 'audiofile'}\n")
    output = base / "transcripts"
    output.mkdir(parents=True, exist_ok=True)
    pending = [f for f in files if args.overwrite or not (output / f.with_suffix('.txt').name).exists()]
    print(f"音声: {len(files)}件 / 処理対象: {len(pending)}件 / 保存先: {output}", flush=True)
    if not pending:
        print("すべて文字起こし済みです。再実行する場合は --overwrite を指定してください。", flush=True)
        return

    print("ライブラリを読み込んでいます…", flush=True)
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"モデル {args.model} を読み込んでいます（{device}）…", flush=True)
    model = whisper.load_model(args.model, device=device)
    failures = []
    for i, path in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] 開始: {path.name}", flush=True)
        started = time.monotonic()
        try:
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            if rate != 16000:
                audio = librosa.resample(audio, orig_sr=rate, target_sr=16000)
            result = model.transcribe(
                np.asarray(audio, dtype=np.float32), language="ja",
                task="transcribe", fp16=device == "cuda", verbose=True,
            )
            target = output / path.with_suffix(".txt").name
            target.write_text(result["text"].strip() + "\n", encoding="utf-8")
            print(f"保存: {target}（{time.monotonic() - started:.1f}秒）", flush=True)
        except Exception as exc:
            failures.append(path.name)
            print(f"失敗: {path.name}: {exc}", flush=True)
    print(f"完了: 成功 {len(pending) - len(failures)}件 / 失敗 {len(failures)}件", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
