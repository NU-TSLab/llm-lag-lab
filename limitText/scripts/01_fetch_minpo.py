# 01_fetch_minpo.py
# e-Gov法令API v1 から民法（法令ID 129AC0000000089）の全文XMLを1回だけ取得し、原本として保存する。

import datetime
import json
import os

import requests

LAW_ID = "129AC0000000089"
URL = f"https://laws.e-gov.go.jp/api/1/lawdata/{LAW_ID}"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    xml_path = os.path.join(RAW_DIR, f"minpo_{LAW_ID}.xml")
    if os.path.exists(xml_path):
        print(f"取得済みのため再取得しません: {xml_path}")
        return

    fetched_at = datetime.datetime.now().astimezone().isoformat()
    res = requests.get(URL, timeout=120)
    res.raise_for_status()
    with open(xml_path, "wb") as f:
        f.write(res.content)

    meta = {
        "law_id": LAW_ID,
        "law_name": "民法",
        "source": "e-Gov法令API v1",
        "url": URL,
        "fetched_at": fetched_at,
        "http_status": res.status_code,
        "bytes": len(res.content),
    }
    with open(os.path.join(RAW_DIR, "fetch_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
