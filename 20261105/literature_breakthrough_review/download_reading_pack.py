"""Download public primary papers only; never access participant data."""
from pathlib import Path
import subprocess
import requests
import json
import time

ROOT = Path(__file__).resolve().parent
PAPERS = {
    "smith_clark_1993": "https://web.stanford.edu/~clark/1990s/Smith.Clark.93.pdf",
    "pon_barry_shieber_2009": "https://aclanthology.org/N09-2027.pdf",
    "ma_2025_speechllm": "https://www.isca-archive.org/interspeech_2025/ma25b_interspeech.pdf",
    "session_assessment_2025": "https://arxiv.org/pdf/2509.16025",
    "reconboost_2024": "https://raw.githubusercontent.com/mlresearch/v235/main/assets/hua24a/hua24a.pdf",
    "qmf_2023": "https://arxiv.org/pdf/2306.02050",
    "rubric_2026": "https://arxiv.org/pdf/2603.16889",
    "fusion_confusion_2025": "https://arxiv.org/pdf/2512.22991",
}
def main():
    out = ROOT / "public_papers"
    out.mkdir(exist_ok=True)
    records = []
    for key, url in PAPERS.items():
        pdf = out / (key + ".pdf")
        record = {"id": key, "url": url}
        try:
            if not pdf.exists():
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError("Not PDF")
                pdf.write_bytes(r.content)
            txt = pdf.with_suffix(".txt")
            subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=True)
            record.update(status="ok", bytes=pdf.stat().st_size)
        except Exception as exc:
            record.update(status="failed", error=str(exc))
        records.append(record)
        print(json.dumps(record), flush=True)
        time.sleep(1)
    (out / "manifest.json").write_text(json.dumps(records, indent=2))
if __name__ == "__main__":
    main()
