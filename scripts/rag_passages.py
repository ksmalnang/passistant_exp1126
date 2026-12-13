"""Measure passage coverage from an existing chapter V capture, without a provider."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.rag_evaluation import ROOT, digest, load_cases, read_ocr
from src.eval.retrieval_recall import ReferenceSpan, passage_recall


def locate(chunk: dict, text: str) -> tuple[int, int] | None:
    excerpt = chunk.get("text") or ""
    if not excerpt:
        return None
    start, end = chunk.get("start_char"), chunk.get("end_char")
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= len(text)
        and text[start:end] == excerpt
    ):
        return start, end
    start = text.find(excerpt)
    if start >= 0 and text.find(excerpt, start + 1) == -1:
        return start, start + len(excerpt)
    return None


def coverage(case: dict, chunks: list[dict], sources: dict[str, str]) -> tuple:
    refs = case["metadata"]["source_refs"]
    documents = {r["document_id"] for r in refs}
    spans, unresolved = [], set()
    for chunk in chunks:
        doc = chunk.get("document_id")
        if not doc:
            unresolved.update(documents)
        elif doc in documents:
            offsets = locate(chunk, sources[doc])
            if offsets is None:
                unresolved.add(doc)
            else:
                spans.append({"document_id": doc, "start_char": offsets[0], "end_char": offsets[1]})
    decisions = []
    for quote, ref in zip(case["reference_contexts"], refs, strict=True):
        doc, start, end = ref["document_id"], ref["start_char"], ref["end_char"]
        if not quote or sources[doc][start:end] != quote:
            decisions.append("invalid_reference")
            continue
        target = ReferenceSpan(doc, start, end)
        hit = passage_recall([[target]], spans, sources)
        if hit:
            decisions.append("hit")
        elif doc in unresolved:
            decisions.append("unknown_chunk_span")
        else:
            decisions.append("miss")
    score = None
    if decisions and all(d in {"hit", "miss"} for d in decisions):
        score = decisions.count("hit") / len(decisions)
    return score, "|".join(decisions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ocr-cache", type=Path, default=ROOT / "data/processed/ocr_cache")
    args = parser.parse_args()
    run = args.run
    manifest = json.loads((run / "run.json").read_text("utf-8"))
    if manifest["split"] == "scenarios":
        parser.error("Passage coverage applies to a main dataset")
    dataset = run / f"{manifest['split']}.jsonl"
    if (
        digest(dataset) != manifest["dataset_sha256"]
        or digest(run / "corpus.json") != manifest["corpus_sha256"]
    ):
        parser.error("Run inputs differ from capture")
    cases = load_cases(dataset)
    records = {
        r["id"]: r for r in map(json.loads, (run / "turns.jsonl").read_text("utf-8").splitlines())
    }
    documents = json.loads((run / "corpus.json").read_text("utf-8"))["documents"]
    sources = {doc["document_id"]: read_ocr(doc, args.ocr_cache)[0] for doc in documents}
    with (run / "passages.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["id", "question_type", "stage", "score", "span_decisions", "chunks", "chars", "reason"]
        )
        for case in cases:
            record = records.get(case["id"])
            for stage in ("primary_chunks", "final_chunks"):
                reason = ""
                if record is None:
                    reason = "missing_turn"
                elif stage not in record:
                    reason = record["error"] or ""
                chunks = (record or {}).get(stage, [])
                score, decisions = (None, "") if reason else coverage(case, chunks, sources)
                writer.writerow(
                    [
                        case["id"],
                        case["metadata"]["question_type"],
                        stage,
                        score,
                        decisions,
                        len(chunks) if not reason else None,
                        sum(len(c.get("text") or "") for c in chunks) if not reason else None,
                        reason or ("unverifiable_span" if score is None else ""),
                    ]
                )


if __name__ == "__main__":
    main()
