#!/usr/bin/env python3
"""ЛР10, Результат 3: векторний індекс FAISS (HNSW) і порівняння двох моделей embeddings.

Вхід : data/docs_clean.jsonl, eval/embeddings_queries.jsonl (20 запитів з дослівними відповідями)
Вихід: docs/embeddings_cmp.md, docs/embeddings_results.json, data/index/<модель>/{hnsw.faiss,chunks.jsonl,vectors.npy,meta.json}

Chunking: стратегія structure (вибір з Результату 2), документи беруться повністю (без ліміту корпусу).
Релевантність: як у chunking.py - контекст із потрібного документа, що містить дослівну відповідь.

Оновлення індексу. HNSW у FAISS не підтримує фізичного видалення, тому:
  delete = tombstone (рядок позначається як видалений і відфільтровується з видачі),
  upsert = delete старих фрагментів документа + додавання нових,
  compact = перебудова графа з живих векторів (без повторного обчислення embeddings).

Запуск:
  pip install numpy sentence-transformers faiss-cpu
  python src/index.py --models intfloat/multilingual-e5-small BAAI/bge-m3 --seed 42
  python src/index.py --models hashing:2048 hashing:4096 --allow-numpy-fallback   (лише перевірка конвеєра)
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from chunking import chunk_structure, evaluate, hashing_vectors, load_docs, load_queries, norm, validate_queries


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# ------------------------------------------------------------------ embeddings
class Enc:
    def __init__(self, name, max_seq=512, batch=16, fp16=False):
        self.name, self.batch, self.model = name, batch, None
        self.e5 = "e5" in name.lower()
        self.device, self.fp16 = "cpu", False
        if name.startswith("hashing"):
            self.dim = int(name.split(":")[1]) if ":" in name else 4096
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(name)
            self.model.max_seq_length = min(self.model.max_seq_length or max_seq, max_seq)
            self.device = str(self.model.device)
            if fp16 and self.device.startswith("cuda"):
                self.model.half()
                self.fp16 = True
            elif fp16:
                print(f"[!] fp16 для {name} пропущено: немає CUDA")
        # label відрізняє кеш і рядки звіту для різних точностей
        self.label = name + ("+fp16" if self.fp16 else "")

    def _enc(self, texts):
        if self.model is None:
            return hashing_vectors(texts, self.dim)
        return self.model.encode(texts, batch_size=self.batch, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 50, convert_to_numpy=True).astype("float32")

    def passages(self, texts):
        return self._enc([("passage: " + t) if self.e5 else t for t in texts])

    def queries(self, texts):
        return self._enc([("query: " + t) if self.e5 else t for t in texts])


def embed_chunks(enc, chunks, out_dir):
    """Вектори фрагментів з кешем на диску. Повертає (vectors, секунди, з_кешу, пристрій)."""
    d = Path(out_dir) / slug(enc.label)
    d.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((enc.name + "\n" + "\n".join(c["text"] for c in chunks)).encode("utf-8")).hexdigest()  # fp16 відокремлено каталогом label
    vp, kp, tp, dp = d / "vectors.npy", d / "key.txt", d / "embed_seconds.txt", d / "embed_device.txt"
    if vp.exists() and kp.exists() and kp.read_text() == key and tp.exists():
        dev = dp.read_text().strip() if dp.exists() else "невідомо (кеш без запису пристрою)"
        return np.load(vp), float(tp.read_text()), True, dev
    t0 = time.time()
    vecs = enc.passages([c["text"] for c in chunks])
    secs = time.time() - t0
    np.save(vp, vecs)
    kp.write_text(key)
    tp.write_text(str(secs))
    dev = f"{enc.device}{'+fp16' if enc.fp16 else ''}"
    dp.write_text(dev)
    return vecs, secs, False, dev


# ------------------------------------------------------------------ бекенди індексу
class FaissHNSW:
    name = "faiss-hnsw"

    def __init__(self, dim, M, efc, efs):
        import faiss
        self.faiss = faiss
        self.idx = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        self.idx.hnsw.efConstruction = efc
        self.idx.hnsw.efSearch = efs

    @property
    def ntotal(self):
        return self.idx.ntotal

    def add(self, v):
        self.idx.add(np.ascontiguousarray(v, dtype="float32"))

    def search(self, q, k, ef):
        self.idx.hnsw.efSearch = max(ef, k)
        return self.idx.search(np.ascontiguousarray(q, dtype="float32"), min(k, self.ntotal))

    def save(self, path):
        self.faiss.write_index(self.idx, str(path))


class NumpyFlat:
    """Точний пошук numpy. Лише для перевірки конвеєра без FAISS (--allow-numpy-fallback)."""
    name = "numpy-exact (НЕ HNSW)"

    def __init__(self, dim, *_):
        self.v = np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self):
        return len(self.v)

    def add(self, v):
        self.v = np.vstack([self.v, np.asarray(v, dtype="float32")])

    def search(self, q, k, ef):
        k = min(k, self.ntotal)
        sims = q @ self.v.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx

    def save(self, path):
        np.save(str(path) + ".npy", self.v)


def make_backend(dim, args):
    try:
        import faiss  # noqa: F401
        return FaissHNSW(dim, args.M, args.ef_construction, args.ef_search)
    except ImportError:
        if not args.allow_numpy_fallback:
            raise SystemExit("Не встановлено faiss. Виконай: pip install faiss-cpu")
        print("[!] faiss не знайдено: використано точний numpy-пошук (лише перевірка конвеєра)")
        return NumpyFlat(dim)


# ------------------------------------------------------------------ сховище з upsert/delete
class Store:
    def __init__(self, dim, chunks, vectors, args):
        self.dim, self.args, self.ef = dim, args, args.ef_search
        self.chunks = list(chunks)
        self.vectors = np.asarray(vectors, dtype="float32")
        self.alive = np.ones(len(self.chunks), dtype=bool)
        self.build_seconds = 0.0
        self._rebuild()

    def _rebuild(self):
        t0 = time.time()
        self.backend = make_backend(self.dim, self.args)
        self.backend.add(self.vectors)
        self.build_seconds = time.time() - t0

    def live(self):
        return int(self.alive.sum())

    def doc_live(self, doc_id):
        return sum(1 for c, a in zip(self.chunks, self.alive) if a and c["doc_id"] == doc_id)

    def add_chunks(self, chunks, vectors):
        self.backend.add(vectors)
        self.chunks += list(chunks)
        self.vectors = np.vstack([self.vectors, np.asarray(vectors, dtype="float32")])
        self.alive = np.concatenate([self.alive, np.ones(len(chunks), dtype=bool)])

    def delete_doc(self, doc_id):
        mask = np.array([c["doc_id"] == doc_id for c in self.chunks]) & self.alive
        self.alive[mask] = False
        return int(mask.sum())

    def upsert_doc(self, doc_id, chunks, vectors):
        n_old = self.delete_doc(doc_id)
        self.add_chunks(chunks, vectors)
        return n_old

    def compact(self):
        keep = self.alive.copy()
        self.chunks = [c for c, a in zip(self.chunks, keep) if a]
        self.vectors = self.vectors[keep]
        self.alive = np.ones(len(self.chunks), dtype=bool)
        self._rebuild()

    def search(self, q, k, flt=None):
        """Повертає для кожного запиту список (score, рядок). Фільтрує видалені та за предикатом flt."""
        total = len(self.chunks)
        fetch = min(total, max(k * 4, k + int((~self.alive).sum()) + k))
        while True:
            D, I = self.backend.search(q, fetch, self.ef)
            res, short = [], False
            for qi in range(len(q)):
                out = []
                for s, j in zip(D[qi], I[qi]):
                    if j < 0 or not self.alive[j] or (flt and not flt(self.chunks[j])):
                        continue
                    out.append((float(s), int(j)))
                    if len(out) == k:
                        break
                short |= len(out) < k
                res.append(out)
            if not short or fetch >= total:
                return res
            fetch = min(total, fetch * 4)

    def alive_parents(self):
        return {c["id"]: {"doc_id": c["doc_id"], "text": c["text"]} for c, a in zip(self.chunks, self.alive) if a}


class EvalAdapter:
    """Дає evaluate() з chunking.py інтерфейс .search(q, k) -> (scores, [рядки])."""
    def __init__(self, store):
        self.store = store

    def search(self, q, k):
        return None, [[j for _, j in r] for r in self.store.search(q, k)]


# ------------------------------------------------------------------ вимірювання
def run_eval(store, enc, queries):
    ev = evaluate(store.chunks, store.alive_parents(), EvalAdapter(store), enc, queries, pool=10)
    return ev


def latency(store, enc, queries, k=10, passes=5, warmup=10):
    """Медіана часу на запит за кілька проходів (одиночні запити, після прогріву)."""
    texts = [q["query"] for q in queries]
    for i in range(warmup):                    # прогрів (GPU/кеші)
        store.search(enc.queries([texts[i % len(texts)]]), k)
    e_ms, s_ms = [], []
    for _ in range(passes):
        for t in texts:
            a = time.perf_counter()
            v = enc.queries([t])
            b = time.perf_counter()
            store.search(v, k)
            c = time.perf_counter()
            e_ms.append((b - a) * 1000)
            s_ms.append((c - b) * 1000)
    return float(np.median(e_ms)), float(np.median(s_ms))


def ann_accuracy(store, ef, n=200, k=10, seed=42):
    """Частка спільних сусідів HNSW і точного пошуку для n випадкових фрагментів-запитів."""
    rng = np.random.default_rng(seed)
    live = np.flatnonzero(store.alive)
    rows = rng.choice(live, size=min(n, len(live)), replace=False)
    Q = store.vectors[rows]
    old_ef, store.ef = store.ef, ef
    t0 = time.perf_counter()
    res = [store.search(Q[i:i + 1], k + 1)[0] for i in range(len(rows))]
    ms = (time.perf_counter() - t0) * 1000 / len(rows)
    store.ef = old_ef
    sims = Q @ store.vectors.T
    sims[:, ~store.alive] = -np.inf
    rec = []
    for i, row in enumerate(rows):
        approx = [j for _, j in res[i] if j != row][:k]
        exact = [j for j in np.argsort(-sims[i]) if j != row][:k]
        rec.append(len(set(approx) & set(exact)) / k)
    return float(np.mean(rec)), ms


def group_stats(ranks, idxs, k=5):
    r = [ranks[i] for i in idxs]
    if not r:
        return None, None
    return sum(1 for x in r if x and x <= k) / len(r), sum(1 / x for x in r if x) / len(r)


# ------------------------------------------------------------------ перевірка upsert/delete
def update_test(store, enc, docs, queries, test_docs, args):
    docmap = {d["doc_id"]: d for d in docs}

    def top(text, k=10):
        return [(store.chunks[j]["doc_id"], store.chunks[j]["text"]) for _, j in store.search(enc.queries([text]), k)[0]]

    out = []
    for doc_id in test_docs:
        q = next(x for x in queries if x["doc_id"] == doc_id)
        # Проба: вектор першого фрагмента документа. Перевіряється механіка індексу (чи повертається саме цей
        # фрагмент), а не якість моделі на тексті запиту.
        probe_row = next(i for i, c in enumerate(store.chunks) if store.alive[i] and c["doc_id"] == doc_id)
        probe_vec = store.vectors[probe_row:probe_row + 1].copy()
        probe_text = store.chunks[probe_row]["text"]

        def hit(doc_id=doc_id, probe_vec=probe_vec, probe_text=probe_text):
            return any(store.chunks[j]["doc_id"] == doc_id and store.chunks[j]["text"] == probe_text
                       for _, j in store.search(probe_vec, 3)[0])
        row = {"doc_id": doc_id, "query": "вектор 1-го фрагмента", "hit_before": hit()}
        live0 = store.live()

        t0 = time.perf_counter()
        n_del = store.delete_doc(doc_id)
        row["delete_ms"] = (time.perf_counter() - t0) * 1000
        row["deleted_chunks"] = n_del
        row["live_count_ok"] = store.live() == live0 - n_del
        row["no_leak_after_delete"] = all(d != doc_id for qq in queries for d, _ in top(qq["query"]))

        chunks, _ = chunk_structure([docmap[doc_id]], args.max_chars, args.min_chars)
        t0 = time.perf_counter()
        vecs = enc.passages([c["text"] for c in chunks])
        store.upsert_doc(doc_id, chunks, vecs)
        row["upsert_ms"] = (time.perf_counter() - t0) * 1000
        row["hit_after_upsert"] = hit()
        row["live_count_restored"] = store.live() == live0

        tag = hashlib.sha1(doc_id.encode()).hexdigest()[:5]
        marker = f"Контрольний маркер оновлення {doc_id}: квазар-{tag} мармуровий єнот перевіряє upsert."
        moddoc = {"doc_id": doc_id, "title": docmap[doc_id]["title"],
                  "sections": docmap[doc_id]["sections"] + [{"heading": "Контрольний розділ", "paragraphs": [(marker + " ") * 6]}]}
        chunks2, _ = chunk_structure([moddoc], args.max_chars, args.min_chars)
        store.upsert_doc(doc_id, chunks2, enc.passages([c["text"] for c in chunks2]))
        row["marker_found"] = any(d == doc_id and norm(marker) in norm(t) for d, t in top(marker, 3))
        row["no_duplicates_modified"] = store.doc_live(doc_id) == len(chunks2)

        store.upsert_doc(doc_id, chunks, vecs)                      # відкат до оригіналу
        row["marker_gone_after_restore"] = not any(norm(marker) in norm(t) for _, t in top(marker, 10))
        row["no_duplicates_restored"] = store.doc_live(doc_id) == len(chunks)
        out.append(row)

    before = (len(store.chunks), store.live())
    t0 = time.perf_counter()
    store.compact()
    comp = {"rows_before": before[0], "live_before": before[1], "rows_after": len(store.chunks),
            "seconds": time.perf_counter() - t0}
    return out, comp


# ------------------------------------------------------------------ звіт
def mark(v):
    return "✓" if v else "✗"


def write_report(path, R, args, queries, test_docs):
    nq = len(queries)
    cross = {i for i, q in enumerate(queries) if q["kind"].startswith("cross-lingual")}
    mono = [i for i in range(nq) if i not in cross]
    en = [i for i, q in enumerate(queries) if q["lang"] == "en"]
    uk = [i for i, q in enumerate(queries) if q["lang"] == "uk"]
    L = ["# Порівняння моделей embeddings та індекс HNSW", "",
         "Згенеровано `src/index.py`. Chunking: structure (вибір з Результату 2). "
         f"Запитів: {nq} (укр. {len(uk)}, англ. {len(en)}; міжмовних {len(cross)}). Індекс: {R[0]['backend']}.", "",
         "## Параметри (зафіксовано)", "",
         f"- HNSW: M = {args.M}, efConstruction = {args.ef_construction}, efSearch = {args.ef_search} (метрика: inner product на нормалізованих векторах, тобто косинус)",
         f"- Максимальна довжина входу моделі: {args.max_seq} токенів; seed = {args.seed}",
         "- Пристрій обчислення embeddings: " + ", ".join(f"{r['name']}: {r['device']}" for r in R) + " (суфікс +fp16 означає половинну точність ваг)",
         "- Вектори фрагментів кешуються на диску; час ембедингу в таблиці це час першого обчислення. Порівнювати цей час можна лише для моделей, обчислених на одному пристрої та з однаковою точністю.", "",
         "## Таблиця 1. Побудова індексу", "",
         "| Модель | Розмірність | Фрагментів | Ембединг корпусу, с | Пристрій ембедингу | Побудова HNSW, с | Розмір індексу, МБ |", "|---|---|---|---|---|---|---|"]
    for r in R:
        L.append(f"| {r['name']} | {r['dim']} | {r['n_chunks']} | {r['embed_s']:.1f}{' (з кешу)' if r['cached'] else ''} | {r['embed_dev']} | {r['build_s']:.2f} | {r['index_mb']:.1f} |")
    L += ["", f"## Таблиця 2. Якість і затримка на {nq} запитах", "",
          "Затримка: медіана 5 проходів по одиночних запитах після прогріву. На ноутбуці вона нестабільна між запусками "
          "(режим живлення, фонове навантаження), тому різницю менш ніж у 2-3 рази між моделями не слід тлумачити як суттєву.", "",
          "| Модель | recall@5 | MRR@10 | Ембединг запиту, мс (медіана) | Пошук HNSW (top-10), мс (медіана) | Разом на запит, мс |", "|---|---|---|---|---|---|"]
    for r in R:
        L.append(f"| {r['name']} | {r['recall5']:.2f} | {r['mrr10']:.3f} | {r['embed_ms']:.1f} | {r['search_ms']:.2f} | {r['embed_ms'] + r['search_ms']:.1f} |")

    def cell(r, idxs):
        a, b = group_stats([x["rank"] for x in r["per_query"]], idxs)
        return "—" if a is None else f"{a:.2f} / {b:.3f}"
    L += ["", "## Таблиця 3. Вплив мови запиту (recall@5 / MRR@10)", "",
          f"| Модель | Одномовні ({len(mono)}) | Міжмовні ({len(cross)}) | Запити англ. ({len(en)}) | Запити укр. ({len(uk)}) |", "|---|---|---|---|---|"]
    for r in R:
        L.append(f"| {r['name']} | {cell(r, mono)} | {cell(r, sorted(cross))} | {cell(r, en)} | {cell(r, uk)} |")

    qid = {q["id"]: i for i, q in enumerate(queries)}
    pairs = [("Q11", "Q19"), ("Q13", "Q20")]
    if all(a in qid and b in qid for a, b in pairs):
        L += ["", "## Таблиця 4. Пари запитів із однаковою відповіддю в різних мовах (позиція в top-10, — = не знайдено)", "",
              "| Пара (англ. / укр.) | " + " | ".join(r["name"] for r in R) + " |", "|---|" + "---|" * len(R)]
        for a, b in pairs:
            cells = []
            for r in R:
                ra, rb = r["per_query"][qid[a]]["rank"], r["per_query"][qid[b]]["rank"]
                cells.append(f"{ra or '—'} / {rb or '—'}")
            L.append(f"| {a} / {b} | " + " | ".join(cells) + " |")

    L += ["", "## Таблиця 5. Позиція першого релевантного контексту по запитах (— = не знайдено в top-10)", "",
          "| Запит | Мова | Тип | " + " | ".join(r["name"] for r in R) + " |", "|---|---|---|" + "---|" * len(R)]
    for i, q in enumerate(queries):
        L.append(f"| {q['id']} | {q['lang']} | {q['kind'].split(' (')[0]} | " + " | ".join(str(r["per_query"][i]["rank"] or "—") for r in R) + " |")

    L += ["", "## Таблиця 6. Точність HNSW відносно точного пошуку та вплив efSearch", "",
          "Для 200 випадкових фрагментів як запитів: частка спільних сусідів у top-10 (ANN recall@10) і час пошуку.", "",
          "| Модель | efSearch | ANN recall@10 | Пошук, мс/запит |", "|---|---|---|---|"]
    for r in R:
        for s in r["ef_sweep"]:
            L.append(f"| {r['name']} | {s['ef']}{' (основний)' if s['ef'] == args.ef_search else ''} | {s['ann_recall10']:.3f} | {s['ms']:.2f} |")

    L += ["", f"## Таблиця 7. Перевірка upsert/delete на {len(test_docs)} документах", "",
          "Для кожного документа: (1) delete; (2) жоден із запитів не повертає його фрагменти; (3) upsert оригіналу; "
          "(4) upsert зміненої версії з контрольним абзацом і пошук цього абзацу; (5) відкат і зникнення маркера; "
          "перевірка відсутності дублікатів. Наявність документа перевіряється пошуком за вектором його першого фрагмента (перевіряється механіка індексу, а не якість моделі). "
          "Видалення виконується tombstone-ом, фізично граф перебудовує compact.", ""]
    for r in R:
        L += [f"**{r['name']}**", "",
              "| Документ | Проба | Знайдено до | Видалено фрагм. | Лічильник ✓ | Без витоку ✓ | Після upsert ✓ | Маркер знайдено ✓ | Без дублікатів ✓ | Маркер зник після відкату ✓ | delete, мс | upsert, мс |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for u in r["update"]:
            nodup = u["no_duplicates_modified"] and u["no_duplicates_restored"]
            L.append(f"| {u['doc_id']} | {u['query']} | {mark(u['hit_before'])} | {u['deleted_chunks']} | {mark(u['live_count_ok'] and u['live_count_restored'])} | "
                     f"{mark(u['no_leak_after_delete'])} | {mark(u['hit_after_upsert'])} | {mark(u['marker_found'])} | {mark(nodup)} | "
                     f"{mark(u['marker_gone_after_restore'])} | {u['delete_ms']:.1f} | {u['upsert_ms']:.0f} |")
        c = r["compaction"]
        L += ["", f"Compact: рядків {c['rows_before']} → {c['rows_after']} (живих було {c['live_before']}), {c['seconds']:.2f} с. "
                  f"recall@5 до тесту {r['recall5']:.2f}, після compact {r['recall5_after']:.2f}; MRR@10 {r['mrr10']:.3f} → {r['mrr10_after']:.3f}.", ""]

    best = sorted(R, key=lambda r: (-r["recall5"], -r["mrr10"], r["embed_ms"] + r["search_ms"]))[0]
    L += ["## Висновок (чернетка, згенерована за даними; перевір і доповни)", "",
          f"Правило: найвищий recall@5, далі MRR@10, далі менша затримка. За ним краща модель: **{best['name']}** "
          f"(recall@5 = {best['recall5']:.2f}, MRR@10 = {best['mrr10']:.3f}, {best['embed_ms'] + best['search_ms']:.0f} мс на запит).", ""]
    for r in R:
        if r is not best:
            L.append(f"- {r['name']}: recall@5 = {r['recall5']:.2f}, MRR@10 = {r['mrr10']:.3f}, {r['embed_ms'] + r['search_ms']:.0f} мс на запит, "
                     f"розмірність {r['dim']}, ембединг корпусу {r['embed_s']:.0f} с.")
    L += ["", f"**Обмеження.** Запитів {nq}: один запит = {100 / nq:.0f} відсоткових пунктів recall@5. Релевантним вважається лише один дослівний фрагмент в одному документі, "
          "тож відповіді з інших документів рахуються як промахи. Запити складено як кандидати за допомогою LLM і мають бути перевірені вручну (див. llm_log). "
          "Для ЛР 11 вибір підтвердить золотий набір із ≥ 40 запитів (Результат 5).", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/docs_clean.jsonl")
    ap.add_argument("--queries", default="eval/embeddings_queries.jsonl")
    ap.add_argument("--models", nargs="+", default=["intfloat/multilingual-e5-small", "BAAI/bge-m3"])
    ap.add_argument("--index-dir", default="data/index")
    ap.add_argument("--report", default="docs/embeddings_cmp.md")
    ap.add_argument("--results-json", default="docs/embeddings_results.json")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-search", type=int, default=64)
    ap.add_argument("--ef-sweep", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--update-docs", nargs="+", default=["rfc768", "rfc792", "cisa_dos", "wiki_uk_firewall", "mitre_t1046"])
    ap.add_argument("--max-chars", type=int, default=1800)
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fp16-for", nargs="*", default=[], help="підрядки назв моделей, для яких вмикати fp16 (лише CUDA), напр. bge-m3")
    ap.add_argument("--show-misses", action="store_true", help="показати, що знайдено замість очікуваного")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-numpy-fallback", action="store_true")
    args = ap.parse_args()
    np.random.seed(args.seed)

    docs, queries = load_docs(args.docs), load_queries(args.queries)
    validate_queries(queries, docs)
    chunks, _ = chunk_structure(docs, args.max_chars, args.min_chars)
    print(f"Фрагментів (structure): {len(chunks)}; запитів: {len(queries)}")

    R = []
    for name in args.models:
        print(f"\n=== {name} ===")
        enc = Enc(name, args.max_seq, args.batch, fp16=any(x in name for x in args.fp16_for))
        print(f"Пристрій: {enc.device}, fp16: {enc.fp16}")
        vecs, embed_s, cached, embed_dev = embed_chunks(enc, chunks, args.index_dir)
        store = Store(vecs.shape[1], chunks, vecs, args)
        ev = run_eval(store, enc, queries)
        if args.show_misses:
            pm, qmap = store.alive_parents(), {q["id"]: q for q in queries}
            for r_ in ev["per_query"]:
                if not r_["rank"] or r_["rank"] > 5:
                    q_ = qmap[r_["id"]]
                    print(f"\n[ПРОМАХ {enc.label}] {q_['id']} ({q_['kind'].split(' (')[0]}), очікувався {q_['doc_id']}, позиція {r_['rank']}: {q_['query']}")
                    for pid in r_["top"][:3]:
                        print(f"    -> {pm[pid]['doc_id']}: {pm[pid]['text'][:150]!r}")
        e_ms, s_ms = latency(store, enc, queries)
        sweep = []
        for ef in args.ef_sweep:
            rec, ms = ann_accuracy(store, ef, seed=args.seed)
            sweep.append({"ef": ef, "ann_recall10": rec, "ms": ms})

        d = Path(args.index_dir) / slug(enc.label)
        idx_path = d / "hnsw.faiss"
        store.backend.save(idx_path)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in store.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        size_file = idx_path if idx_path.exists() else Path(str(idx_path) + ".npy")
        meta = {"model": name, "label": enc.label, "device": enc.device, "fp16": enc.fp16, "dim": int(vecs.shape[1]), "M": args.M, "efConstruction": args.ef_construction,
                "efSearch": args.ef_search, "backend": store.backend.name, "n_chunks": len(chunks)}
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        upd, comp = update_test(store, enc, docs, queries, args.update_docs, args)
        ev2 = run_eval(store, enc, queries)
        R.append({"name": enc.label, "device": enc.device, "dim": int(vecs.shape[1]), "n_chunks": len(chunks), "embed_s": embed_s, "embed_dev": embed_dev, "cached": cached,
                  "build_s": store.build_seconds, "index_mb": os.path.getsize(size_file) / 1e6, "backend": store.backend.name,
                  "recall5": ev["recall5"], "mrr10": ev["mrr10"], "per_query": ev["per_query"],
                  "embed_ms": e_ms, "search_ms": s_ms, "ef_sweep": sweep, "update": upd, "compaction": comp,
                  "recall5_after": ev2["recall5"], "mrr10_after": ev2["mrr10"]})
        print(f"recall@5={ev['recall5']:.2f}  MRR@10={ev['mrr10']:.3f}  embed={e_ms:.1f} мс  search={s_ms:.2f} мс  "
              f"upd_ok={all(all(v for k, v in u.items() if isinstance(v, bool)) for u in upd)}")

    write_report(args.report, R, args, queries, args.update_docs)
    Path(args.results_json).write_text(json.dumps({"seed": args.seed, "params": vars(args), "results": R}, ensure_ascii=False, indent=2, default=float),
                                       encoding="utf-8")
    print(f"\nЗвіт: {args.report}")


if __name__ == "__main__":
    main()