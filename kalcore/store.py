"""KAL library: folder/docs -> SQLite (FTS5 trigram + optional pure-CPU float32 vectors, Hybrid RRF).

Zero external vector DB required (single *.db file). Backward-compatible with existing
Lamellar KAL SQLite databases via automatic non-destructive ALTER TABLE migration.
Nothing is ever deleted: changed files or upserted doc_keys mark old rows active=0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import zipfile
from typing import Any
from xml.etree import ElementTree as ET

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .embedder import PureCPUEmbedder, blob_to_vec, vec_to_blob
from .words import W

EXTS = (".md", ".txt", ".docx")
TARGET, HARD = 500, 1000  # chunk size (characters)
STOP = set(W["stop_chars"])
SHORT_W = 0.6  # weight of a 2-character Chinese n-gram relative to longer terms
RRF_K = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS source (
    id INTEGER PRIMARY KEY,
    root TEXT,
    path TEXT,
    rel TEXT,
    sha TEXT,
    active INTEGER DEFAULT 1,
    added INTEGER
);
CREATE TABLE IF NOT EXISTS chunk (
    id INTEGER PRIMARY KEY,
    source_id INTEGER,
    ord INTEGER,
    ref TEXT,
    text TEXT,
    active INTEGER DEFAULT 1,
    doc_key TEXT DEFAULT '',
    layer TEXT DEFAULT 'chunk',
    vec BLOB DEFAULT NULL,
    vec_dim INTEGER DEFAULT 0,
    meta TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS chunk_ref ON chunk(ref, active);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(text, tokenize='trigram');
"""


def lib_path(cfg: dict[str, Any], lib: str = "default") -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", lib):
        raise ValueError(f"bad library name: {lib!r}")
    d = os.path.join(os.path.expanduser(cfg.get("state_dir") or "~/.lamellar"), "kal")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, lib + ".db")


def _migrate_chunk_columns(c: sqlite3.Connection) -> None:
    cols = {r[1] for r in c.execute("PRAGMA table_info(chunk)").fetchall()}
    additions = (
        ("doc_key", "TEXT DEFAULT ''"),
        ("layer", "TEXT DEFAULT 'chunk'"),
        ("vec", "BLOB DEFAULT NULL"),
        ("vec_dim", "INTEGER DEFAULT 0"),
        ("meta", "TEXT DEFAULT ''"),
    )
    changed = False
    for col, ddl in additions:
        if col not in cols:
            c.execute(f"ALTER TABLE chunk ADD COLUMN {col} {ddl}")
            changed = True
    c.execute("CREATE INDEX IF NOT EXISTS chunk_dockey ON chunk(doc_key, active)")
    c.execute("CREATE INDEX IF NOT EXISTS chunk_layer ON chunk(layer, active)")
    if changed:
        c.commit()


def connect(path: str) -> sqlite3.Connection:
    """Connect and auto-migrate legacy KAL SQLite files non-destructively."""
    c = sqlite3.connect(path, timeout=30)
    c.executescript(SCHEMA)
    _migrate_chunk_columns(c)
    return c


# ---------- reading files ----------
def read_docx(path: str) -> str:
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paras = []
    for p in root.iter(ns + "p"):
        t = "".join(x.text or "" for x in p.iter(ns + "t"))
        paras.append(t)
    return "\n\n".join(x for x in paras if x.strip())


def read_text(path: str) -> str:
    if path.lower().endswith(".docx"):
        return read_docx(path)
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8", "utf-16", "big5", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _split_long(line: str) -> list[str]:
    parts, cur = [], ""
    for piece in re.split(r"(?<=[\u3002\uff01\uff1f\uff1b.!?;])", line):
        if len(cur) + len(piece) > HARD and cur:
            parts.append(cur)
            cur = ""
        while len(piece) > HARD:
            parts.append(piece[:HARD])
            piece = piece[HARD:]
        cur += piece
    if cur:
        parts.append(cur)
    return parts


def split(text: str) -> list[str]:
    """Paragraph-aware chunks of about TARGET characters, never above HARD."""
    chunks, cur = [], ""
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        para = para.strip()
        if not para:
            continue
        for line in [l for l in para.split("\n") if l.strip()]:
            for piece in _split_long(line.strip()):
                if cur and len(cur) + len(piece) + 1 > HARD:
                    chunks.append(cur)
                    cur = ""
                cur = (cur + "\n" + piece) if cur else piece
        if len(cur) >= TARGET:
            chunks.append(cur)
            cur = ""
        elif cur:
            cur += "\n"
    if cur.strip():
        chunks.append(cur.strip())
    return [c.strip() for c in chunks if c.strip()]


def _files(folder: str):
    for d, subs, names in os.walk(folder):
        subs[:] = sorted(s for s in subs if not s.startswith("."))
        for n in sorted(names):
            if n.lower().endswith(EXTS) and not n.startswith((".", "~$")):
                yield os.path.join(d, n)


def _embed_chunks_safe(embedder: PureCPUEmbedder | None, texts: list[str]) -> list[tuple[bytes | None, int]]:
    if not embedder or not texts or not embedder.available():
        return [(None, 0)] * len(texts)
    vecs = embedder.embed_batch(texts)
    if not vecs or len(vecs) != len(texts):
        return [(None, 0)] * len(texts)
    return [(vec_to_blob(v), int(v.size)) for v in vecs]


def add_folder(c: sqlite3.Connection, folder: str, embedder: PureCPUEmbedder | None = None) -> dict[str, int]:
    """Index a folder (or one file). Unchanged files skipped; changed files mark old rows active=0."""
    folder = os.path.abspath(os.path.expanduser(folder))
    if not os.path.exists(folder):
        raise FileNotFoundError(folder)
    root_name = os.path.basename(folder.rstrip(os.sep)) or "root"
    files = [folder] if os.path.isfile(folder) else list(_files(folder))
    st = dict(added=0, changed=0, skipped=0, chunks=0, embedded=0, unreadable=0)
    now = int(time.time())
    for fp in files:
        rel = (
            root_name
            if os.path.isfile(folder)
            else root_name + "/" + os.path.relpath(fp, folder).replace(os.sep, "/")
        )
        try:
            text = read_text(fp)
        except Exception:
            st["unreadable"] += 1
            continue
        sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
        old = c.execute("SELECT id, sha FROM source WHERE path=? AND active=1", (fp,)).fetchone()
        if old and old[1] == sha:
            st["skipped"] += 1
            continue
        if old:
            c.execute("UPDATE source SET active=0 WHERE id=?", (old[0],))
            c.execute("UPDATE chunk SET active=0 WHERE source_id=?", (old[0],))
            st["changed"] += 1
        else:
            st["added"] += 1
        sid = c.execute(
            "INSERT INTO source(root, path, rel, sha, added) VALUES (?,?,?,?,?)",
            (folder, fp, rel, sha, now),
        ).lastrowid
        parts = split(text)
        veclist = _embed_chunks_safe(embedder, parts)
        for i, (t, (vblob, vdim)) in enumerate(zip(parts, veclist)):
            cid = c.execute(
                "INSERT INTO chunk(source_id, ord, ref, text, doc_key, layer, vec, vec_dim) VALUES (?,?,?,?,?,?,?,?)",
                (sid, i + 1, f"{rel}#{i + 1}", t, rel, "chunk", vblob, vdim),
            ).lastrowid
            c.execute("INSERT INTO chunk_fts(rowid, text) VALUES (?,?)", (cid, t))
            if vblob is not None:
                st["embedded"] += 1
        st["chunks"] += len(parts)
    c.commit()
    return st


def upsert_doc(
    c: sqlite3.Connection,
    doc_key: str,
    title: str,
    summary_text: str,
    detail_chunks: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    embedder: PureCPUEmbedder | None = None,
) -> dict[str, Any]:
    """Idempotent upsert by stable doc_key (e.g. 'notes:doc:42') with summary + chunk layers.

    Marks previous active rows for doc_key inactive (ZERO DELETE), inserts fresh summary + detail chunks
    with both FTS5 trigram and pure-CPU float32 vectors.
    """
    dk = (doc_key or "").strip()
    if not dk:
        raise ValueError("doc_key must be non-empty")
    sum_txt = (summary_text or "").strip()
    details = [x.strip() for x in (detail_chunks or []) if (x or "").strip()]
    if not sum_txt and not details:
        raise ValueError("upsert_doc requires summary_text or detail_chunks")

    meta_json = json.dumps(meta or {}, ensure_ascii=False)
    combined_for_sha = f"{title}\n{sum_txt}\n" + "\n---\n".join(details) + f"\n{meta_json}"
    sha = hashlib.sha1(combined_for_sha.encode("utf-8")).hexdigest()

    old = c.execute("SELECT id, sha FROM source WHERE path=? AND active=1", (dk,)).fetchone()
    if old and old[1] == sha:
        # Ensure existing rows have vectors if embedder is now available
        if embedder and embedder.available():
            missing = c.execute(
                "SELECT id, text FROM chunk WHERE source_id=? AND active=1 AND (vec IS NULL OR vec_dim=0)",
                (old[0],),
            ).fetchall()
            if missing:
                veclist = _embed_chunks_safe(embedder, [r[1] for r in missing])
                for (cid, _), (vblob, vdim) in zip(missing, veclist):
                    if vblob is not None:
                        c.execute("UPDATE chunk SET vec=?, vec_dim=? WHERE id=?", (vblob, vdim, cid))
                c.commit()
        return {"doc_key": dk, "status": "unchanged", "chunks": 0, "embedded": 0}

    replaced = False
    if old:
        c.execute("UPDATE source SET active=0 WHERE id=?", (old[0],))
        c.execute("UPDATE chunk SET active=0 WHERE source_id=?", (old[0],))
        replaced = True
    # Also guard any legacy rows with same doc_key
    c.execute("UPDATE chunk SET active=0 WHERE doc_key=? AND active=1", (dk,))

    now = int(time.time())
    sid = c.execute(
        "INSERT INTO source(root, path, rel, sha, added) VALUES (?,?,?,?,?)",
        ("upsert", dk, dk, sha, now),
    ).lastrowid

    entries: list[tuple[int, str, str, str]] = []
    if sum_txt:
        body = sum_txt if sum_txt.startswith("# ") else f"# {title}\n{sum_txt}"
        entries.append((0, f"{dk}#summary", "summary", body))
    for i, dt in enumerate(details, 1):
        entries.append((i, f"{dk}#{i}", "chunk", dt))

    veclist = _embed_chunks_safe(embedder, [e[3] for e in entries])
    embedded = 0
    for (ord_, ref, layer, txt), (vblob, vdim) in zip(entries, veclist):
        cid = c.execute(
            "INSERT INTO chunk(source_id, ord, ref, text, doc_key, layer, vec, vec_dim, meta) VALUES (?,?,?,?,?,?,?,?,?)",
            (sid, ord_, ref, txt, dk, layer, vblob, vdim, meta_json),
        ).lastrowid
        c.execute("INSERT INTO chunk_fts(rowid, text) VALUES (?,?)", (cid, txt))
        if vblob is not None:
            embedded += 1
    c.commit()
    return {
        "doc_key": dk,
        "status": "updated" if replaced else "inserted",
        "chunks": len(entries),
        "embedded": embedded,
    }


def reindex(c: sqlite3.Connection, embedder: PureCPUEmbedder, batch_size: int = 16, force: bool = False) -> dict[str, int]:
    """Compute or refresh float32 vectors for active chunks using pure-CPU embedder."""
    if not embedder or not embedder.available():
        return {"total": 0, "embedded": 0, "skipped": 0}
    sql = "SELECT id, text FROM chunk WHERE active=1" if force else "SELECT id, text FROM chunk WHERE active=1 AND (vec IS NULL OR vec_dim=0)"
    rows = c.execute(sql).fetchall()
    embedded = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        veclist = _embed_chunks_safe(embedder, [r[1] for r in batch])
        for (cid, _), (vblob, vdim) in zip(batch, veclist):
            if vblob is not None:
                c.execute("UPDATE chunk SET vec=?, vec_dim=? WHERE id=?", (vblob, vdim, cid))
                embedded += 1
        c.commit()
    total_active = c.execute("SELECT COUNT(*) FROM chunk WHERE active=1").fetchone()[0]
    return {"total": total_active, "embedded": embedded, "skipped": max(0, total_active - len(rows))}


# ---------- lexical search (FTS5 trigram + 2-char LIKE + IDF) ----------
EN_STOP = set(
    "the and for are was were with that this from what which who how why when where does did has have had not but you your "
    "can will would should could into about than then them they their there here its our out all any per via".split()
)


def query_terms(q: str, max_terms: int = 40) -> list[str]:
    """Sentence -> terms: raw words + Chinese 3-/2-grams (stop chars removed) + latin/Greek/Hebrew words."""
    raw = [
        t
        for t in re.split(
            r'[\s,\uff0c\u3001\u3002\uff1f\uff01\uff1a\uff1b\u300c\u300d\u300e\u300f\uff08\uff09()\u300a\u300b\u3008\u3009\[\]"?!.;:]+',
            q or "",
        )
        if t
    ]
    out, seen = [], set()

    def add(t: str) -> None:
        t = t.lower()
        if t in seen or len(t) < 2:
            return
        if re.fullmatch(r"[a-z][a-z\-]*", t) and (len(t) < 3 or t in EN_STOP):
            return
        seen.add(t)
        out.append(t)

    for t in raw:
        if re.search(r"[\u4e00-\u9fff]", t) and len(t) <= 6 and not any(ch in STOP for ch in t):
            add(t)
        for han in re.findall(r"[\u4e00-\u9fff]+", t):
            for run in re.split("[" + "".join(STOP) + "]+", han):
                for n in (3, 2):
                    for i in range(len(run) - n + 1):
                        add(run[i : i + n])
        for m in re.findall(r"[A-Za-z0-9\u0370-\u03ff\u1f00-\u1fff\u0590-\u05ff][A-Za-z0-9\u0370-\u03ff\u1f00-\u1fff\u0590-\u05ff\-.:]{1,}", t):
            add(m)
    return out[:max_terms]


def _weight(t: str) -> float:
    return SHORT_W if len(t) == 2 and re.fullmatch(r"[\u4e00-\u9fff]{2}", t) else 1.0


def _match_ids(c: sqlite3.Connection, term: str) -> set[int]:
    if len(term) >= 3:
        q = '"' + term.replace('"', '""') + '"'
        try:
            return {
                r[0]
                for r in c.execute(
                    "SELECT chunk_fts.rowid FROM chunk_fts JOIN chunk ON chunk.rowid=chunk_fts.rowid "
                    "WHERE chunk_fts MATCH ? AND chunk.active=1",
                    (q,),
                )
            }
        except sqlite3.OperationalError:
            pass
    return {
        r[0]
        for r in c.execute(
            "SELECT rowid FROM chunk WHERE text LIKE ? AND active=1", ("%" + term + "%",)
        )
    }


def _rank_lexical(
    c: sqlite3.Connection,
    terms: list[str],
    k: int,
    allowed_ids: set[int] | None = None,
) -> list[tuple[int, float]]:
    n = c.execute("SELECT count(*) FROM chunk WHERE active=1").fetchone()[0]
    if not n or not terms:
        return []
    total, score = 0.0, {}
    for t in terms:
        ids = _match_ids(c, t)
        if allowed_ids is not None:
            ids &= allowed_ids
        w = _weight(t) * math.log(1 + n / (len(ids) or 1))
        if not ids:
            w = _weight(t) * math.log(1 + n)
        total += w
        for i in ids:
            score[i] = score.get(i, 0.0) + w
    top = sorted(score.items(), key=lambda x: -x[1])[:k]
    return [(rid, round(s / total, 3)) for rid, s in top] if total > 0 else []


def _rank_vector(
    c: sqlite3.Connection,
    q: str,
    k: int,
    embedder: PureCPUEmbedder | None,
    allowed_ids: set[int] | None = None,
) -> list[tuple[int, float]]:
    if not embedder or not embedder.available():
        return []
    rows = c.execute(
        "SELECT rowid, vec, vec_dim FROM chunk WHERE active=1 AND vec IS NOT NULL AND vec_dim > 0"
    ).fetchall()
    if allowed_ids is not None:
        rows = [r for r in rows if r[0] in allowed_ids]
    if not rows:
        return []
    qv = embedder.embed_one(q)
    if qv is None or qv.size == 0:
        return []
    qdim = int(qv.size)
    rids: list[int] = []
    if np is None:
        return []
    vecs: list[Any] = []
    for rid, blob, dim in rows:
        if int(dim) != qdim:
            continue
        v = blob_to_vec(blob, qdim)
        if v.size == qdim:
            rids.append(int(rid))
            vecs.append(v)
    if not vecs:
        return []
    mat = np.vstack(vecs)
    sims = mat @ qv  # both already L2-normalized -> exact cosine in [-1, 1]
    take = min(k, len(rids))
    if take < len(rids):
        idx = np.argpartition(sims, -take)[-take:]
        idx = idx[np.argsort(-sims[idx])]
    else:
        idx = np.argsort(-sims)
    return [(rids[int(i)], round(float(sims[int(i)]), 4)) for i in idx]


def _allowed_rowids(
    c: sqlite3.Connection,
    exclude_keys: set[str] | None = None,
    layers: set[str] | None = None,
) -> set[int] | None:
    if not exclude_keys and not layers:
        return None
    rows = c.execute("SELECT rowid, doc_key, layer FROM chunk WHERE active=1").fetchall()
    ex = {str(x) for x in (exclude_keys or set())}
    out: set[int] = set()
    for rid, dk, ly in rows:
        if ex and (dk in ex or any(dk.startswith(p) for p in ex if p.endswith(":"))):
            continue
        if layers and (ly or "chunk") not in layers:
            continue
        out.add(int(rid))
    return out


def search(
    c: sqlite3.Connection,
    q: str,
    k: int = 5,
    min_rel: float = 0.0,
    rel_top: float = 0.0,
    embedder: PureCPUEmbedder | None = None,
    min_cos: float = 0.38,
    rel_gap: float = 0.0,
    exclude_keys: set[str] | None = None,
    layers: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search (FTS5 trigram + pure-CPU Cosine via RRF fusion) with relevance gates.

    - Backward-compatible with legacy callers passing only (c, q, k, min_rel, rel_top).
    - When vectors exist & embedder is available, combines lexical + vector rankings with RRF
      and computes a calibrated relevance score `rel` in [0, 1] so irrelevant queries return [].
    - `exclude_keys` guarantees a passage cannot self-recall its own prior card during blind runs.
    """
    allowed = _allowed_rowids(c, exclude_keys=exclude_keys, layers=layers)
    if allowed is not None and not allowed:
        return []

    pool_k = max(k * 4, 20)
    lex_ranked = _rank_lexical(c, query_terms(q), pool_k, allowed_ids=allowed)
    vec_ranked = _rank_vector(c, q, pool_k, embedder=embedder, allowed_ids=allowed)

    # Pure lexical mode (no vectors or no embedder) -> preserve exact legacy semantics
    if not vec_ranked:
        out: list[dict[str, Any]] = []
        best = lex_ranked[0][1] if lex_ranked else 0.0
        for rid, rel in lex_ranked[:k]:
            if rel < min_rel or rel < rel_top * best:
                continue
            if rel_gap > 0 and best >= 0.85 and rel < best - rel_gap:
                continue
            ref, text, dk, ly, meta = c.execute(
                "SELECT ref, text, doc_key, layer, meta FROM chunk WHERE rowid=?", (rid,)
            ).fetchone()
            out.append({
                "ref": ref, "text": text, "rel": rel, "lex": rel, "cos": None,
                "doc_key": dk, "layer": ly, "meta": json.loads(meta) if meta else {}, "via": "fts",
            })
        return out

    # Hybrid RRF fusion (lexical + pure-CPU vector)
    lex_rank_map = {rid: (rank, sc) for rank, (rid, sc) in enumerate(lex_ranked, 1)}
    vec_rank_map = {rid: (rank, sc) for rank, (rid, sc) in enumerate(vec_ranked, 1)}
    cand_ids = set(lex_rank_map) | set(vec_rank_map)

    fused: list[tuple[int, float, float, float, float]] = []
    for rid in cand_ids:
        lr, lsc = lex_rank_map.get(rid, (9999, 0.0))
        vr, vsc = vec_rank_map.get(rid, (9999, 0.0))
        # Vector-only hits must clear absolute cosine floor (min_cos) to prevent semantic hallucination
        if lsc < max(min_rel, 0.05) and vsc < min_cos:
            continue
        rrf = (1.0 / (RRF_K + lr) if lr < 9999 else 0.0) + (1.0 / (RRF_K + vr) if vr < 9999 else 0.0)
        # Calibrated rel in [0, 1] reflecting strongest direct evidence (boosted when both agree)
        both_bonus = 0.08 if (lsc >= 0.1 and vsc >= min_cos) else 0.0
        rel = round(min(1.0, max(lsc, vsc) + both_bonus), 3)
        fused.append((rid, rrf, rel, lsc, vsc))

    fused.sort(key=lambda x: (-x[1], -x[2]))
    if not fused:
        return []

    best_rel = max(x[2] for x in fused)
    best_rrf = fused[0][1]
    out = []
    for rid, rrf, rel, lsc, vsc in fused:
        if len(out) >= k:
            break
        if rel < min_rel:
            continue
        if rel_top > 0 and rrf < rel_top * best_rrf and rel < rel_top * best_rel:
            continue
        if rel_gap > 0 and best_rel >= 0.65 and rel < best_rel - rel_gap:
            continue
        ref, text, dk, ly, meta = c.execute(
            "SELECT ref, text, doc_key, layer, meta FROM chunk WHERE rowid=?", (rid,)
        ).fetchone()
        via = "hybrid" if (lsc > 0 and vsc > 0) else ("vec" if vsc > 0 else "fts")
        out.append({
            "ref": ref,
            "text": text,
            "rel": rel,
            "lex": round(lsc, 3),
            "cos": round(vsc, 4) if vsc > 0 else None,
            "rrf": round(rrf, 5),
            "doc_key": dk,
            "layer": ly,
            "meta": json.loads(meta) if meta else {},
            "via": via,
        })
    return out


def read_ref(c: sqlite3.Connection, ref: str) -> dict[str, Any] | None:
    r = c.execute(
        "SELECT c.text, c.ord, c.source_id, s.rel FROM chunk c JOIN source s ON s.id=c.source_id "
        "WHERE c.ref=? AND c.active=1",
        (ref,),
    ).fetchone()
    if r:
        text, ord_, sid, rel = r
        nb = [
            x[0]
            for x in c.execute(
                "SELECT ref FROM chunk WHERE source_id=? AND ord IN (?,?) AND active=1 ORDER BY ord",
                (sid, ord_ - 1, ord_ + 1),
            )
        ]
        return {"ref": ref, "text": text, "neighbours": nb}
    return None


def title_of(c: sqlite3.Connection, ref: str) -> str:
    r = c.execute("SELECT source_id FROM chunk WHERE ref=? AND active=1", (ref,)).fetchone()
    if not r:
        return ""
    for (t,) in c.execute(
        "SELECT text FROM chunk WHERE source_id=? AND active=1 ORDER BY ord", (r[0],)
    ):
        if t.startswith("# "):
            return t[2:].split("\n", 1)[0].strip()
    return ""


def status(c: sqlite3.Connection) -> dict[str, int]:
    g = lambda sql: c.execute(sql).fetchone()[0]
    return {
        "files": g("SELECT count(*) FROM source WHERE active=1"),
        "chunks": g("SELECT count(*) FROM chunk WHERE active=1"),
        "embedded": g("SELECT count(*) FROM chunk WHERE active=1 AND vec IS NOT NULL AND vec_dim > 0"),
        "summaries": g("SELECT count(*) FROM chunk WHERE active=1 AND layer='summary'"),
    }
