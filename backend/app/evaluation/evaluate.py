"""Evaluation.

  python -m app.evaluation.evaluate                 retrieval metrics (no API key needed)
  python -m app.evaluation.evaluate --answers       also grade generated answers (uses Gemini)
"""
import argparse
import json
import re
import time
from pathlib import Path

from app import pipeline
from app.ingest import build_chunks
from app.retriever import Retriever

HERE = Path(__file__).parent
QUESTIONS = json.loads((HERE / "test_questions.json").read_text(encoding="utf-8"))


def normalise(text):
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def contains(text, term):
    """"a|b" means either. Numbers must match whole, so "3" does not match "30"."""
    text = normalise(text)
    return any(re.search(rf"(?<![\w.]){re.escape(a)}(?!\d|\.\d)", text) for a in term.split("|"))


def relevant(chunk, case):
    return chunk.source == case["source"] and all(contains(chunk.text, t) for t in case["must"])


def retrieval_metrics(retriever, method, k):
    cases = [c for c in QUESTIONS if c["source"]]
    hit = mrr = precision = recall = source = 0
    missed = []
    for case in cases:
        found = [h.chunk for h in retriever.search(case["q"], k=k, method=method)]
        flags = [relevant(c, case) for c in found]
        total = sum(relevant(c, case) for c in retriever.chunks)
        hit += any(flags)
        mrr += next((1 / i for i, f in enumerate(flags, 1) if f), 0)
        precision += sum(flags) / k
        recall += sum(flags) / total if total else 0
        source += bool(found) and found[0].source == case["source"]
        if not any(flags):
            missed.append(case["q"])
    n = len(cases)
    return {"hit": hit / n, "mrr": mrr / n, "precision": precision / n, "recall": recall / n,
            "top1_source": source / n, "missed": missed}


def compare():
    lines = ["| Configuration | Hit@k | MRR | Precision@k | Recall@k | Top-1 document |",
             "|---|---|---|---|---|---|"]
    configs = [("chunk 500", 500, True), ("chunk 900", 900, True), ("chunk 1400", 1400, True),
               ("chunk 900, no de-dup", 900, False)]
    misses = {}
    for label, size, dedupe in configs:
        retriever = Retriever(build_chunks(size=size, dedupe=dedupe))
        methods = ["keyword"] if retriever.mode == "keyword-only" else ["keyword", "dense", "hybrid"]
        for method in methods:
            for k in (3, 5):
                m = retrieval_metrics(retriever, method, k)
                name = f"{label}, {method}, k={k}"
                lines.append(f"| {name} | {m['hit']:.2f} | {m['mrr']:.2f} | {m['precision']:.2f} "
                             f"| {m['recall']:.2f} | {m['top1_source']:.2f} |")
                misses[name] = m["missed"]
    return "\n".join(lines), misses


def answer_metrics(delay):
    retriever = Retriever()
    rows, errors = [], 0
    for case in QUESTIONS:
        try:
            result = pipeline.ask(retriever, case["q"])
        except Exception as error:
            print("ERROR", case["q"], error)
            errors += 1
            continue
        time.sleep(delay)  # stay inside free-tier rate limits
        answered = bool(result["sources"])
        if case["source"] is None:
            ok = not answered
            cited = None
        else:
            ok = answered and all(contains(result["answer"], t) for t in case["must"])
            cited = any(s["document"] == case["source"] for s in result["sources"])
        rows.append({"q": case["q"], "answerable": case["source"] is not None, "pass": ok,
                     "citation_ok": cited, "numbers_supported": result["warning"] is None,
                     "answer": result["answer"]})
    (HERE / "answer_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), "utf-8")

    def rate(values):
        return f"{sum(values) / len(values):.0%} ({sum(values)}/{len(values)})" if values else "n/a"

    print("\nAnswer correctness :", rate([r["pass"] for r in rows if r["answerable"]]))
    print("Citation accuracy  :", rate([r["citation_ok"] for r in rows if r["answerable"]]))
    print("Correct abstention :", rate([r["pass"] for r in rows if not r["answerable"]]))
    print("Figures supported  :", rate([r["numbers_supported"] for r in rows if r["answerable"]]))
    print("API errors         :", errors)
    print("Read answer_results.json by hand too: keyword matching is only a first check.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--delay", type=float, default=8.0)
    args = parser.parse_args()
    if args.answers:
        answer_metrics(args.delay)
    else:
        table, misses = compare()
        (HERE / "retrieval_results.md").write_text(table + "\n", "utf-8")
        print(table)
        for name, missed in misses.items():
            if name.startswith("chunk 900,") and name.endswith("k=5"):
                print("\nMissed by", name, missed)
