"""RAG over the appliance manual: pdftotext -> section chunks (~100 words) -> bge-small
embeddings + SQLite FTS5. Retrieval is hybrid: BM25 on the exact KWS keywords fused with
cosine similarity on the rebuilt question (reciprocal rank fusion).

  python rag.py build [manual.pdf]      # index the manual
  python rag.py search "why door not open" --words why door not
"""
import argparse, json, math, re, sqlite3, subprocess, sys, time
from array import array
from pathlib import Path

from config import MANUAL_PDF, RAG_DB, CHUNK_WORDS, TOP_K, BGE_QUERY_PREFIX, QUESTION_WORDS
import llm

# ---------- build ----------

def pdf_text(pdf: Path) -> str:
    return subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"],
                          check=True, capture_output=True, text=True).stdout


def looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 60 or s.endswith((".", ",", ";", ":")) and not s.isupper():
        return False
    words = s.split()
    if len(words) > 8 or not any(c.isalpha() for c in s):
        return False
    if re.match(r"^(\d+(\.\d+)*\.?|[A-Z]\.)\s+\w", s):  # "3.2 Cleaning", "A. Safety"
        return True
    return s.isupper() or sum(w[0].isupper() for w in words if w[0].isalpha()) >= max(1, len(words) - 1)


def sections(text: str):
    title, buf = "General", []
    for raw in text.replace("\f", "\n").splitlines():
        line = raw.strip()
        if looks_like_heading(line) and buf and len(" ".join(buf).split()) > 15:
            yield title, " ".join(buf)
            title, buf = line.title() if line.isupper() else line, []
        elif looks_like_heading(line) and not buf:
            title = line.title() if line.isupper() else line
        elif line:
            buf.append(line)
    if buf:
        yield title, " ".join(buf)


def chunk(section_text: str, target=CHUNK_WORDS):
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", section_text).strip())
    cur, n = [], 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > target * 1.3:
            yield " ".join(cur); cur, n = [], 0
        cur.append(s); n += w
    if cur:
        yield " ".join(cur)


def build(pdf: Path, db: Path):
    t0 = time.perf_counter()
    rows = []
    for title, body in sections(pdf_text(pdf)):
        for c in chunk(body):
            if len(c.split()) >= 8:
                rows.append((title, c))
    if not rows:
        sys.exit("no text extracted; is the PDF scanned? (needs OCR)")
    vecs = []
    for i in range(0, len(rows), 16):
        vecs += llm.embed([f"{t}: {c}" for t, c in rows[i:i + 16]])
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, section TEXT, text TEXT, emb BLOB);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(section, text, content='chunks', content_rowid='id',
                                                   tokenize='porter unicode61');
    """)
    for (title, c), v in zip(rows, vecs):
        cur = con.execute("INSERT INTO chunks(section, text, emb) VALUES (?,?,?)",
                          (title, c, array("f", _unit(v)).tobytes()))
        con.execute("INSERT INTO chunks_fts(rowid, section, text) VALUES (?,?,?)", (cur.lastrowid, title, c))
    con.commit()
    print(f"indexed {len(rows)} chunks from {len(set(t for t, _ in rows))} sections "
          f"in {time.perf_counter() - t0:.1f}s -> {db}")


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]

# ---------- search ----------

_cache = {}

def _load(db: Path):
    if db not in _cache:
        con = sqlite3.connect(db, check_same_thread=False)
        rows = con.execute("SELECT id, section, text, emb FROM chunks").fetchall()
        _cache[db] = (con, {r[0]: (r[1], r[2], array("f", r[3])) for r in rows})
    return _cache[db]


def search(question: str, words=None, k=TOP_K, db: Path = RAG_DB):
    """Return (chunks, seconds). words = raw KWS keywords for the exact-match leg."""
    t = time.perf_counter()
    con, rows = _load(db)
    terms = [w for w in (words or re.findall(r"[a-z]+", question.lower())) if w not in QUESTION_WORDS]
    bm25 = []
    if terms:
        q = " OR ".join(f'"{w}"' for w in dict.fromkeys(terms))
        bm25 = [r[0] for r in con.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT 20", (q,))]
    qv = _unit(llm.embed([BGE_QUERY_PREFIX + question])[0])
    dense = sorted(rows, key=lambda i: -sum(a * b for a, b in zip(qv, rows[i][2])))[:20]
    score = {}
    for lst in (bm25, dense):
        for rank, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + 1.0 / (60 + rank)
    top = sorted(score, key=score.get, reverse=True)[:k]
    return [{"id": i, "section": rows[i][0], "text": rows[i][1], "score": round(score[i], 4)} for i in top], \
        time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("pdf", nargs="?", default=str(MANUAL_PDF))
    s = sub.add_parser("search"); s.add_argument("question"); s.add_argument("--words", nargs="*")
    a = ap.parse_args()
    if a.cmd == "build":
        build(Path(a.pdf), RAG_DB)
    else:
        res, dt = search(a.question, a.words)
        print(json.dumps(res, indent=2)); print(f"{dt * 1000:.0f} ms")
