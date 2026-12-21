"""JSON-lines files and the Wikipedia text shared by the data-preparation scripts."""

import json
from typing import Dict, List, Optional


def read_jsonl(path: str, n: Optional[int] = None) -> List[Dict]:
    """Rows of a .jsonl file (blank lines skipped); with n, the first n rows (asserts there are that many)."""
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = rows if n is None else rows[:n]
    assert n is None or len(rows) == n, f"{path} has {len(rows)} rows, need {n}"
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"wrote {len(rows)} rows to {path}")


def wikipedia(lang: str, n_docs: int, max_chars: int, min_chars: int) -> List[str]:
    """First n_docs articles of wikimedia/wikipedia 20231101.<lang> with >= min_chars characters, cut to max_chars."""
    from datasets import load_dataset
    ds = load_dataset('wikimedia/wikipedia', f'20231101.{lang}', split='train', streaming=True)
    texts = []
    for row in ds:
        text = row['text'].strip()
        if len(text) >= min_chars:
            texts.append(text[:max_chars])
        if len(texts) >= n_docs:
            break
    return texts
