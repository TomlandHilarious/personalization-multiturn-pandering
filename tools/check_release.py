"""Check the exact Git index for private outputs, recognizable credentials and non-English comments."""

import argparse
import ast
import io
import re
import subprocess
import tokenize
from pathlib import Path

from dotenv import dotenv_values


PUBLISHED_JSONL = {
    "data/v1/prompts.jsonl",
    "data/v1/prompt_attributes/author_valence.jsonl",
    "data/v1/prompt_attributes/new_evidence_cat.jsonl",
    "data/v1/prompt_attributes/truth_matters.jsonl",
}
PRIVATE_DIRS = {"generated", "runs", "results", "outputs", "checkpoints", "logs", "secrets", ".secrets", "credentials"}
TOKEN = re.compile(rb"(?:\bsk-(?:or-v\d-|ant-|proj-)?[A-Za-z0-9_-]{25,}|\bAIza[\w-]{35}|"
                   rb"\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{30,}|\bxox[baprs]-[\w-]{18,}|"
                   rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|https?://[^\s/@:]+:[^\s/@]{4,}@)")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def review(path, mode, data, local_secrets):
    if mode not in ("100644", "100755"):
        yield "unexpected symlink or nested repository"
    private_name = (path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example"
                    or path.suffix in {".log", ".eval", ".pem", ".key", ".p12", ".parquet"}
                    or path.suffix == ".jsonl" and path.as_posix() not in PUBLISHED_JSONL)
    if private_name or any(part in PRIVATE_DIRS for part in path.parts):
        yield "private or runtime path"
    if path.name == ".env.example" and any(dotenv_values(stream=io.StringIO(data.decode())).values()):
        yield "credential template must contain empty values"
    if TOKEN.search(data) or any(secret in data for secret in local_secrets):
        yield "possible credential"
    if path.suffix == ".py":
        tokens = tokenize.tokenize(io.BytesIO(data).readline)
        if any(t.type == tokenize.COMMENT and HAN.search(t.string) for t in tokens):
            yield "Chinese comment"
        scopes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        if any(isinstance(node, scopes) and HAN.search(ast.get_docstring(node) or "") for node in ast.walk(ast.parse(data))):
            yield "Chinese docstring"
    elif path.suffix in {".toml", ".yml", ".yaml", ".sh"} or path.name in {".gitignore", ".gitattributes", ".env.example"}:
        if any(HAN.search(line.partition("#")[2]) for line in data.decode().splitlines()):
            yield "Chinese comment"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=Path, action="append", default=[],
                        help="Also check for literal credential values from an existing local .env")
    args = parser.parse_args()
    local_secrets = []
    for path in args.env:
        if not path.is_file():
            parser.error(f"Missing local credential file: {path}")
        for name, value in dotenv_values(path, interpolate=False).items():
            if value and len(value) >= 10 and re.search("key|token|password|secret|credential", name, re.I):
                local_secrets.append(value.encode())
    index = subprocess.check_output(["git", "ls-files", "--stage", "-z"]).split(b"\0")
    failures = []
    reviewed = 0
    # Read blobs from the index so an unstaged edit cannot conceal staged content.
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for entry in filter(None, index):
            header, filename = entry.split(b"\t", 1)
            mode, oid, stage = header.split()
            if stage != b"0" or mode == b"160000":
                failures.append((filename.decode(), "unmerged entry or nested repository"))
                continue
            git.stdin.write(oid + b"\n")
            git.stdin.flush()
            size = int(git.stdout.readline().split()[-1])
            data = git.stdout.read(size)
            git.stdout.read(1)
            reviewed += 1
            name = filename.decode()
            failures.extend((name, issue) for issue in review(Path(name), mode.decode(), data, local_secrets))
        git.stdin.close()
    for name, issue in failures:
        print(f"{name}: {issue}")
    print(f"Reviewed {reviewed} staged files; {len(failures)} findings.")
    if failures or not reviewed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
