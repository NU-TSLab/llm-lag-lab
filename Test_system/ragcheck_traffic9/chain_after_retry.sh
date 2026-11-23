#!/usr/bin/env bash
# ragcheck_pooled のやり直し（エラー 27 件）が終わってから、ragcheck_traffic9 の評価を始める（LLM に同時に 2 つかけないため）
cd "$(dirname "$0")"
PID="$1"
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') ragcheck_pooled のやり直しが終わったので、ragcheck_traffic9 を始める" >> out/run.log
./ragcheck9.sh start >> out/run.log 2>&1
