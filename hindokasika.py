# hindokasika.py
from sqlalchemy import create_engine
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

engine = create_engine(
    "postgresql://postgres:uytrewq@localhost:5432/ragdb"
)

df = pd.read_sql("""
    SELECT frequency
    FROM technical_terms
""", engine)

# ---------- 1. raw ----------
plt.figure(figsize=(8, 5))
plt.hist(df["frequency"], bins=50)
plt.xlabel("frequency")
plt.ylabel("count")
plt.title("Frequency distribution (raw)")
plt.tight_layout()
plt.savefig("freq_raw.png")
plt.close()

# ---------- 2. log ----------
df["log_frequency"] = np.log(df["frequency"] + 1)

plt.figure(figsize=(8, 5))
plt.hist(df["log_frequency"], bins=50)
plt.xlabel("log(frequency + 1)")
plt.ylabel("count")
plt.title("Frequency distribution (log)")
plt.tight_layout()
plt.savefig("freq_log.png")
plt.close()

# ---------- 3. threshold ----------
plt.figure(figsize=(8, 5))
plt.hist(df["log_frequency"], bins=50)

plt.axvline(np.log(3), linestyle="--", label="freq = 3")
plt.axvline(np.log(10), linestyle="--", label="freq = 10")

plt.xlabel("log(frequency + 1)")
plt.ylabel("count")
plt.title("Current difficulty thresholds")
plt.legend()
plt.tight_layout()
plt.savefig("freq_threshold.png")
plt.close()

print("saved: freq_raw.png, freq_log.png, freq_threshold.png")
