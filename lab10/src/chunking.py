import argparse
import hashlib
import json
import re
import time
import zlib
from pathlib import Path

import numpy as np


# Дані
def load_docs(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_queries(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def norm(s):
    s = s.lower().replace("\u2019", "'").replace("\u02bc", "'")
    return re.sub(r"\s+", " ", s).strip()


def split_long(par, max_chars):
    if len(par) <= max_chars:
        return [par]
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", par):
        while len(sent) > max_chars:
            parts.append((cur + " " + sent[:max_chars]).strip() if cur else sent[:max_chars])
            cur, sent = "", sent[max_chars:]
        if len(cur) + len(sent) + 1 > max_chars and cur:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


def pack(paras, target, max_chars):
    out, cur = [], ""
    for p in paras:
        for piece in split_long(p, max_chars):
            if cur and len(cur) + len(piece) + 1 > target:
                out.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n{piece}" if cur else piece
    if cur:
        out.append(cur)
    return out


# Cтратегії
# Кожна повертає (chunks, parents):
#   chunks : [{id, doc_id, section, text, parent_id}]  - те, що індексується
#   parents: {parent_id: {doc_id, text}}               - те, що повертається як контекст
def chunk_fixed(docs, size=1000, overlap=200):
    chunks, parents = [], {}
    for d in docs:
        text = "\n".join(p for s in d["sections"] for p in s["paragraphs"])
        n, start, i = len(text), 0, 0
        while start < n:
            end = min(n, start + size)
            if end < n:
                cut = text.rfind(" ", start + int(size * 0.6), end)
                if cut > start:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                cid = f"{d['doc_id']}-fx{i:04d}"
                chunks.append({"id": cid, "doc_id": d["doc_id"], "section": "", "text": piece, "parent_id": cid})
                parents[cid] = {"doc_id": d["doc_id"], "text": piece}
                i += 1
            if end >= n:
                break
            start = max(end - overlap, start + 1)
            sp = text.find(" ", start, end)
            if sp != -1:
                start = sp + 1
    return chunks, parents


def structure_units(docs, max_chars=1800, min_chars=300):
    # Розділи -> блоки: довгі ділимо по абзацах, короткі зливаємо з наступними
    units = []
    for d in docs:
        pieces = []
        for s in d["sections"]:
            for part in pack(s["paragraphs"], max_chars, max_chars):
                pieces.append((s["heading"], part))
        buf = None
        for heading, part in pieces:
            if buf is not None and len(buf[1]) < min_chars and len(buf[1]) + len(part) <= max_chars:
                buf = (buf[0], f"{buf[1]}\n{heading}\n{part}")
            else:
                if buf is not None:
                    units.append((d["doc_id"], buf[0], buf[1]))
                buf = (heading, part)
        if buf is not None:
            units.append((d["doc_id"], buf[0], buf[1]))
    return units


def chunk_structure(docs, max_chars=1800, min_chars=300):
    chunks, parents = [], {}
    per_doc = {}
    for doc_id, heading, body in structure_units(docs, max_chars, min_chars):
        i = per_doc.get(doc_id, 0)
        per_doc[doc_id] = i + 1
        cid = f"{doc_id}-st{i:04d}"
        text = f"{heading}\n{body}"
        chunks.append({"id": cid, "doc_id": doc_id, "section": heading, "text": text, "parent_id": cid})
        parents[cid] = {"doc_id": doc_id, "text": text}
    return chunks, parents


def chunk_hierarchical(docs, max_chars=1800, min_chars=300, child_size=350):
    _, parents = chunk_structure(docs, max_chars, min_chars)
    chunks = []
    for pid, par in parents.items():
        heading, _, body = par["text"].partition("\n")
        for j, piece in enumerate(pack(body.split("\n"), child_size, int(child_size * 1.5))):
            chunks.append({"id": f"{pid}-c{j:02d}", "doc_id": par["doc_id"], "section": heading,
                           "text": f"{heading}\n{piece}", "parent_id": pid})
    return chunks, parents


# Еmbeddings та індекс
def hashing_vectors(texts, dim=4096):
    """Заглушка для перевірки конвеєра (bag-of-words). НЕ використовується для результатів звіту."""
    m = np.zeros((len(texts), dim), dtype="float32")
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            m[i, zlib.crc32(w.encode()) % dim] += 1.0
    m = np.log1p(m)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


class Embedder:
    def __init__(self, name):
        self.name, self.model = name, None
        self.e5 = "e5" in name.lower()
        if name != "hashing":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(name)

    def _enc(self, texts):
        if self.model is None:
            return hashing_vectors(texts)
        v = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True)
        return v.astype("float32")

    def passages(self, texts):
        return self._enc([("passage: " + t) if self.e5 else t for t in texts])

    def queries(self, texts):
        return self._enc([("query: " + t) if self.e5 else t for t in texts])


class VectorIndex:
    def __init__(self, vectors):
        self.v = np.ascontiguousarray(vectors, dtype="float32")
        self.faiss = None
        try:
            import faiss
            self.faiss = faiss.IndexFlatIP(self.v.shape[1])
            self.faiss.add(self.v)
        except ImportError:
            pass

    def search(self, q, k):
        k = min(k, len(self.v))
        if self.faiss is not None:
            return self.faiss.search(np.ascontiguousarray(q, dtype="float32"), k)
        sims = q @ self.v.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx


def build_index(name, chunks, emb, out_dir):
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((emb.name + "\n" + "\n".join(c["text"] for c in chunks)).encode("utf-8")).hexdigest()
    vec_path, key_path = d / "vectors.npy", d / "key.txt"
    t0 = time.time()
    if vec_path.exists() and key_path.exists() and key_path.read_text() == key:
        vectors = np.load(vec_path)
        cached = True
    else:
        vectors = emb.passages([c["text"] for c in chunks])
        np.save(vec_path, vectors)
        key_path.write_text(key)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        cached = False
    idx = VectorIndex(vectors)
    return idx, time.time() - t0, cached


# Оцінювання
def validate_queries(queries, docs):
    text = {d["doc_id"]: norm(" ".join(p for s in d["sections"] for p in s["paragraphs"])) for d in docs}
    bad = [q["id"] for q in queries if q["doc_id"] not in text or norm(q["answer"]) not in text[q["doc_id"]]]
    if bad:
        raise SystemExit(f"Запити {bad}: answer не знайдено дослівно в документі. Виправ eval/chunking_queries.jsonl.")


def evaluate(chunks, parents, index, emb, queries, k=5, depth=10, pool=120):
    pnorm = {pid: norm(p["text"]) for pid, p in parents.items()}
    qv = emb.queries([q["query"] for q in queries])
    t0 = time.time()
    _, I = index.search(qv, pool)
    ms = (time.time() - t0) * 1000 / len(queries)
    rows = []
    for qi, q in enumerate(queries):
        seen = []
        for j in I[qi]:
            pid = chunks[j]["parent_id"]
            if pid not in seen:
                seen.append(pid)
            if len(seen) == depth:
                break
        a, rank = norm(q["answer"]), None
        for r, pid in enumerate(seen, 1):
            if parents[pid]["doc_id"] == q["doc_id"] and a in pnorm[pid]:
                rank = r
                break
        rows.append({"id": q["id"], "rank": rank, "top": seen[:k],
                     "ctx_chars": sum(len(parents[p]["text"]) for p in seen[:k])})
    n = len(rows)
    return {
        "recall5": sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n,
        "mrr10": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "ctx5": sum(r["ctx_chars"] for r in rows) / n,
        "search_ms": ms, "per_query": rows,
    }


# Звіт
def write_report(path, results, args, queries, sweep_names):
    n_queries = len(queries)
    main = [r for r in results if r["name"] not in sweep_names]
    best = sorted(main, key=lambda r: (-r["recall5"], -r["mrr10"], r["ctx5"]))[0]
    L = ["# Порівняння стратегій chunking", "",
         "Згенеровано `src/chunking.py`. Однакова модель embeddings для всіх стратегій: "
         f"`{args.model}`. Запитів: {n_queries}. Розмір контексту = сумарна довжина top-5 повернутих контекстів (символи).", "",
         "Параметри: fixed = {}/{} символів (розмір/overlap); structure = блок до {} символів, "
         "короткі (< {}) зливаються; hierarchical = child ≈ {} символів, parent = блок structure.".format(
             args.fixed_size, args.fixed_overlap, args.max_chars, args.min_chars, args.child_size), "",
         "## Таблиця 1. Порівняння стратегій", "",
         "| Стратегія | Фрагментів в індексі | Сер. розмір індексованого фрагмента, симв. | recall@5 | MRR@10 | Сер. розмір контексту top-5, симв. | Побудова індексу, с | Пошук, мс/запит |",
         "|---|---|---|---|---|---|---|---|"]

    def row(r):
        return (f"| {r['name']} | {r['n_chunks']} | {r['avg_chunk']:.0f} | {r['recall5']:.2f} | {r['mrr10']:.3f} | "
                f"{r['ctx5']:.0f} | {r['build_s']:.1f}{' (з кешу)' if r['cached'] else ''} | {r['search_ms']:.1f} |")
    L += [row(r) for r in main]
    if sweep_names:
        L += ["", "## Таблиця 2. Вплив розміру та overlap (fixed)", "",
              "| Варіант | Фрагментів | Сер. розмір, симв. | recall@5 | MRR@10 | Сер. контекст top-5, симв. |", "|---|---|---|---|---|---|"]
        for r in results:
            if r["name"] in sweep_names or r["name"] == "fixed":
                L.append(f"| {r['name']} | {r['n_chunks']} | {r['avg_chunk']:.0f} | {r['recall5']:.2f} | {r['mrr10']:.3f} | {r['ctx5']:.0f} |")
    names = [r["name"] for r in main]
    L += ["", "## Таблиця 3. Позиція першого релевантного контексту по запитах (— = не знайдено в top-10)", "",
          "| Запит | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for i in range(n_queries):
        cells = []
        for r in main:
            rk = r["per_query"][i]["rank"]
            cells.append(str(rk) if rk else "—")
        L.append(f"| {main[0]['per_query'][i]['id']} | " + " | ".join(cells) + " |")
    cross = {i for i, q in enumerate(queries) if q.get("kind", "").startswith("cross-lingual")}
    mono = [i for i in range(n_queries) if i not in cross]
    L += ["", "## Таблиця 4. recall@5 / MRR@10 окремо для одномовних і міжмовних запитів", "",
          f"Одномовних запитів: {len(mono)}, міжмовних (cross-lingual): {len(cross)}.", "",
          "| Стратегія | recall@5 одномовні | MRR@10 одномовні | recall@5 міжмовні | MRR@10 міжмовні |", "|---|---|---|---|---|"]

    def grp(r, idxs):
        pq = [r["per_query"][i]["rank"] for i in idxs]
        if not pq:
            return "—", "—"
        return (f"{sum(1 for x in pq if x and x <= 5) / len(pq):.2f}",
                f"{sum(1 / x for x in pq if x) / len(pq):.3f}")
    for r in results:
        a, b = grp(r, mono)
        c, d = grp(r, sorted(cross))
        L.append(f"| {r['name']} | {a} | {b} | {c} | {d} |")
    L += ["", "## Вибір стратегії (чернетка, згенерована за даними; перевір і доповни)", "",
          f"Правило вибору: найвищий recall@5; за рівності вищий MRR@10; далі менший розмір контексту.",
          f"За цим правилом обрано **{best['name']}**: recall@5 = {best['recall5']:.2f}, MRR@10 = {best['mrr10']:.3f}, "
          f"середній контекст top-5 = {best['ctx5']:.0f} символів.", ""]
    for r in main:
        if r is not best:
            L.append(f"- {r['name']}: recall@5 = {r['recall5']:.2f}, MRR@10 = {r['mrr10']:.3f}, контекст = {r['ctx5']:.0f} символів "
                     f"(різниця з обраною: recall {r['recall5'] - best['recall5']:+.2f}, контекст {r['ctx5'] - best['ctx5']:+.0f}).")
    L += ["", f"**Обмеження.** Запитів лише {n_queries}: один запит = {100 / n_queries:.0f} відсоткових пунктів recall@5, тож різниця в один запит не є статистично значущою. "
          "Тестові запити та фрагменти-відповіді складено як кандидати за допомогою LLM і перевірено вручну (див. llm_log). "
          "Для ЛР 11 остаточний вибір підтвердить золотий набір із ≥ 40 запитів (Результат 5).", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L), encoding="utf-8")


# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/docs_clean.jsonl")
    ap.add_argument("--queries", default="eval/chunking_queries.jsonl")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--index-dir", default="data/chunking")
    ap.add_argument("--report", default="docs/chunking_cmp.md")
    ap.add_argument("--results-json", default="docs/chunking_results.json")
    ap.add_argument("--fixed-size", type=int, default=1000)
    ap.add_argument("--fixed-overlap", type=int, default=200)
    ap.add_argument("--max-chars", type=int, default=1800)
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--child-size", type=int, default=350)
    ap.add_argument("--sweep", action="store_true", help="додатково порівняти розміри/overlap для fixed")
    ap.add_argument("--show-misses", action="store_true", help="показати, що знайдено замість очікуваного (для стратегії structure)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    np.random.seed(args.seed)

    docs, queries = load_docs(args.docs), load_queries(args.queries)
    validate_queries(queries, docs)
    emb = Embedder(args.model)

    plan = [("fixed", lambda: chunk_fixed(docs, args.fixed_size, args.fixed_overlap)),
            ("structure", lambda: chunk_structure(docs, args.max_chars, args.min_chars)),
            ("hierarchical", lambda: chunk_hierarchical(docs, args.max_chars, args.min_chars, args.child_size))]
    sweep_names = []
    if args.sweep:
        for size, ov in [(500, 100), (1500, 300), (1000, 0)]:
            nm = f"fixed_{size}_{ov}"
            sweep_names.append(nm)
            plan.append((nm, (lambda s=size, o=ov: chunk_fixed(docs, s, o))))

    results = []
    for name, build in plan:
        chunks, parents = build()
        index, secs, cached = build_index(name, chunks, emb, args.index_dir)
        ev = evaluate(chunks, parents, index, emb, queries)
        ev.update({"name": name, "n_chunks": len(chunks), "avg_chunk": sum(len(c["text"]) for c in chunks) / len(chunks),
                   "build_s": secs, "cached": cached})
        results.append(ev)
        if args.show_misses and name == "structure":
            qmap = {q["id"]: q for q in queries}
            for row in ev["per_query"]:
                if not row["rank"] or row["rank"] > 5:
                    q = qmap[row["id"]]
                    print(f"\n[ПРОМАХ] {q['id']} ({q['kind']}) очікувався {q['doc_id']}: {q['query']}")
                    for pid in row["top"][:3]:
                        t = parents[pid]["text"].replace("\n", " ")[:150]
                        print(f"    -> {parents[pid]['doc_id']}: {t}")
        print(f"{name:14} chunks={len(chunks):5} avg={ev['avg_chunk']:6.0f}  recall@5={ev['recall5']:.2f}  "
              f"MRR@10={ev['mrr10']:.3f}  ctx5={ev['ctx5']:.0f}  build={secs:.1f}s")

    write_report(args.report, results, args, queries, sweep_names)
    Path(args.results_json).write_text(json.dumps({"model": args.model, "seed": args.seed, "results": results},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Звіт: {args.report}")


if __name__ == "__main__":
    main()