#!/usr/bin/env python3
"""既存DBを変更せずPerovskite_tree_dbを構築する。"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def run(command: list[str], database: str | None = None, capture: bool = False):
    db = CONFIG["database"]
    env = os.environ.copy()
    password_name = db["password_env"]
    if password_name not in env:
        raise RuntimeError(f"Set {password_name} before execution")
    env["PGPASSWORD"] = env[password_name]
    base = ["psql", "-v", "ON_ERROR_STOP=1", "-h", db["host"], "-p", str(db["port"]),
            "-U", env.get(db["user_env"], "postgres")]
    if database:
        base += ["-d", database]
    return subprocess.run(base + command, check=True, env=env, text=True,
                          capture_output=capture)


def database_exists(name: str) -> bool:
    result = run(["-Atqc", "SELECT 1 FROM pg_database WHERE datname='" + name + "'"],
                 "postgres", capture=True)
    return result.stdout.strip() == "1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-db", default="Perovskite_hier_DB")
    args = parser.parse_args()
    target = CONFIG["database"]["name"]
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", target + args.source_db):
        raise ValueError("Unsafe database identifier")
    if not database_exists(args.source_db):
        raise RuntimeError(f"Source database does not exist: {args.source_db}")
    created = False
    if not database_exists(target):
        run(["-c", f'CREATE DATABASE "{target}" TEMPLATE "{args.source_db}"'], "postgres")
        created = True
    run(["-f", str(ROOT / "migrations/001_create_hierarchy_nodes.sql")], target)
    run(["-f", str(ROOT / "populate_hierarchy.sql")], target)
    validation = run([
        "-At", "-F", "|", "-c",
        """SELECT (SELECT count(*) FROM metadata),
                  (SELECT count(*) FROM documents),
                  (SELECT count(*) FROM hierarchy_nodes),
                  (SELECT count(*) FROM hierarchy_nodes WHERE embedding IS NULL),
                  (SELECT count(*) FROM hierarchy_nodes WHERE level=0),
                  (SELECT count(*) FROM hierarchy_nodes WHERE level=1),
                  (SELECT count(*) FROM hierarchy_nodes WHERE level=2),
                  (SELECT count(*) FROM hierarchy_nodes WHERE level>0 AND parent_id IS NULL)"""
    ], target, capture=True).stdout.strip().split("|")
    keys = ("papers", "documents", "nodes", "null_embeddings", "L0", "L1", "L2",
            "non_root_without_parent")
    report = {"database": target, "source_database": args.source_db, "database_created": created,
              **dict(zip(keys, map(int, validation))), "embedding_reused": True}
    if report["papers"] != 40 or report["documents"] != report["nodes"] \
            or report["null_embeddings"] or report["non_root_without_parent"]:
        raise RuntimeError(f"Validation failed: {report}")
    output = ROOT / "build_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
