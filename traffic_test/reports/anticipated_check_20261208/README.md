# 想定質問（anticipated_questions_traffic.json）の確認（2026-12-08）

- 注意：このファイルに理解度推定の値は入っていない。「低・中・高」は leak_risk（答えが漏れる危険度）
- estimate.py：102 文を実験サイトと同じ推定（tt-est-2026-12-08。問題文の語を除く）に通した。各文を「その問題で最初の質問」として扱う（前の会話なし）
- estimates.json / estimates.csv：結果（level_08c が今のサイト、level_08b は問題文の語を除かない前の版）
- 結果：08c 低 81・中 15・高 6／08b 低 24・中 42・高 36。受付の判定（tt_chat_guard）で断られる文は 0
- 2026-12-08 夕：推定を tt-est-2026-12-08b（一般的な語の一覧・複数の語の意味の質問）にして計算し直した → 低 88・中 9・高 5。
  estimates.json / .csv は新しい版。前の版（tt-est-2026-12-08）の結果は estimates_08.json / .csv
