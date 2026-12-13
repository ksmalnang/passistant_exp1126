"""Validate chapter V inputs offline or explicitly capture a manual LangGraph run."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import shutil
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "experiments/rag_evaluation"
SPLITS = ("development", "final", "scenarios")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path: Path) -> list[dict]:
    from src.eval.dataset import load_dataset

    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    if path.stem == "scenarios":
        for row in rows:
            for field in ("turns", "criteria"):
                items = row[field]
                if (
                    not isinstance(items, list)
                    or not items
                    or not all(isinstance(item, str) and item.strip() for item in items)
                ):
                    raise ValueError(f"{row['id']}: invalid {field}")
    else:
        load_dataset(path)
    seen = set()
    for row in rows:
        if not row["id"] or row["id"] in seen:
            raise ValueError(f"{path.name}: duplicate or empty id {row['id']!r}")
        seen.add(row["id"])
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def read_ocr(doc: dict, cache: Path) -> tuple[str, dict[int, str]]:
    key = doc["document_id"]
    records = json.loads((cache / key / "pages.json").read_text("utf-8"))["pages"]
    pages = {page["page"]: page["extracted_text"] for page in records}
    full = "\n\n".join(pages[n] for n in sorted(pages) if pages[n]).strip()
    if hashlib.sha256(full.encode()).hexdigest() != doc["ocr_text_sha256"]:
        raise ValueError(f"{key}: OCR differs from corpus.json")
    return full, pages


def check_inputs(pack: Path, cache: Path) -> None:
    corpus = json.loads((pack / "corpus.json").read_text("utf-8"))
    texts, pages = {}, {}
    for doc in corpus["documents"]:
        key = doc["document_id"]
        pdf = ROOT / doc["local_source"]
        if not pdf.is_file():
            pdf = ROOT / "data/raw" / f"{key}.pdf"
        if digest(pdf) != doc["sha256"]:
            raise ValueError(f"{key}: PDF differs from corpus.json")
        texts[key], pages[key] = read_ocr(doc, cache)
    case_ids, questions = set(), set()
    for split in SPLITS:
        rows = load_cases(pack / f"{split}.jsonl")
        for row in rows:
            key = row["id"]
            if key in case_ids:
                raise ValueError(f"Repeated ID across splits: {key}")
            case_ids.add(key)
            if split == "scenarios":
                continue
            question = " ".join(row["user_input"].casefold().split())
            if question in questions:
                raise ValueError(f"{key}: repeated main question")
            questions.add(question)
            meta = row["metadata"]
            if meta["split"] != split or not row["reference_contexts"]:
                raise ValueError(f"{key}: missing evidence or incorrect split")
            if set(meta["source_doc_ids"]) != {r["document_id"] for r in meta["source_refs"]}:
                raise ValueError(f"{key}: source document IDs disagree")
            for quote, ref in zip(row["reference_contexts"], meta["source_refs"], strict=True):
                doc = ref["document_id"]
                start, end = ref["start_char"], ref["end_char"]
                if (
                    not 0 <= start < end <= len(texts[doc])
                    or texts[doc][start:end] != quote
                    or quote not in pages[doc][ref["pdf_page"]]
                ):
                    raise ValueError(f"{key}: invalid page or OCR span {ref}")
        print(f"{split}: {len(rows)} cases")


def index_inventory(collection: str) -> dict[str, int]:
    from src.clients.qdrant import get_qdrant_client

    client = get_qdrant_client()
    counts = Counter()
    offset = None
    while True:
        points, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=["document_id"], with_vectors=False
        )
        counts.update(str((p.payload or {}).get("document_id")) for p in points)
        if offset is None:
            return dict(counts)


async def capture(pack: Path, split: str, out: Path) -> None:
    from src.config import get_settings

    settings = get_settings()
    if out.exists():
        raise FileExistsError(f"Choose a new directory for this attempt: {out}")
    if not settings.OPENAI_API_KEY:
        raise ValueError("Capture requires OPENAI_API_KEY")
    cases = load_cases(pack / f"{split}.jsonl")
    counts = index_inventory(settings.QDRANT_COLLECTION_NAME)
    corpus = json.loads((pack / "corpus.json").read_text("utf-8"))
    required = {doc["document_id"] for doc in corpus["documents"]}
    if required != counts.keys():
        raise ValueError(
            f"Index differs from the frozen corpus. Missing: {sorted(required - counts.keys())}. "
            f"Extra: {sorted(counts.keys() - required)}. Check corpus.json and collection."
        )

    from src.agent import PASsistantAgent
    from src.graphs.checkpointing import create_checkpointer
    from src.graphs.workflow import WorkflowNodes, compile_app
    from src.services.followup import JevFollowUpClassifier
    from src.services.response_generation import ResponseContextBuilder
    from src.utils.nodes import ErrorHandlerNode, ResponseNode, RetrievalNode, RouterNode
    from src.utils.nodes.prompts import GROUNDING_EDITOR_PROMPT, RESPONSE_SYSTEM_PROMPT

    # Observe the real merge before graph expansion can evict a ranked seed.
    primary: list[dict] = []

    class ObservedRetrieval(RetrievalNode):
        async def run(self, state):
            update = await super().run(state)
            if "retrieved_chunks" in update:
                trace["primary_chunks"] = list(primary)
            return update

        def _merge_results(self, current, incoming, query_variant):
            ranked = super()._merge_results(current, incoming, query_variant)
            primary[:] = ranked[: self.top_k]
            return ranked

    class ObservedContext(ResponseContextBuilder):
        def build(self, state, chunks=None):
            block = super().build(state, chunks)
            trace.update(final_chunks=chunks or [], generator_context=block)
            return block

    trace: dict[str, Any] = {}
    graph = compile_app(
        checkpointer=create_checkpointer(),
        nodes=WorkflowNodes(
            router=RouterNode(),
            retrieval=ObservedRetrieval(follow_up_classifier=JevFollowUpClassifier()),
            response=ResponseNode(context_builder=ObservedContext()),
            error_handler=ErrorHandlerNode(),
        ),
    )
    out.mkdir(parents=True, exist_ok=False)
    dataset = out / f"{split}.jsonl"
    shutil.copyfile(pack / dataset.name, dataset)
    shutil.copyfile(pack / "corpus.json", out / "corpus.json")
    shutil.copyfile(pack / "review.md", out / "review.md")
    active_settings = (
        "QDRANT_COLLECTION_NAME",
        "RETRIEVAL_STRATEGY",
        "RETRIEVAL_TOP_K",
        "RETRIEVAL_MAX_QUERY_VARIANTS",
        "EMBEDDING_MODEL",
        "EMBEDDING_PROVIDER",
        "RERANKER_PROVIDER",
        "RERANKER_MODEL",
        "RERANKER_FALLBACK_MODEL",
        "RERANKER_FALLBACK_PROVIDER",
        "GRAPH_RAG_ENABLED",
        "GRAPH_RAG_ROUTING",
        "LLM_MODEL",
        "LLM_PROVIDER",
        "LLM_REASONING_ENABLED",
        "LLM_REASONING_MAX_TOKENS",
        "LLM_REASONING_EFFORT",
        "QUERY_REWRITE_MODEL",
        "QUERY_REWRITE_PROVIDER",
        "GROUNDING_EDITOR_ENABLED",
        "CHUNK_SIZE_TOKENS",
        "CHUNK_OVERLAP_TOKENS",
        "CHUNK_ENCODING",
        "GLM_LAYOUT_MODEL",
        "REDIS_CACHE_TTL_SECONDS",
    )
    prompts = {
        "response": (settings.RESPONSE_PROMPT_FILE, RESPONSE_SYSTEM_PROMPT),
        "editor": (settings.GROUNDING_EDITOR_PROMPT_FILE, GROUNDING_EDITOR_PROMPT),
    }
    manifest = {
        "run_id": out.name,
        "started_at": datetime.now(UTC).isoformat(),
        "split": split,
        "dataset_sha256": digest(dataset),
        "corpus_sha256": digest(out / "corpus.json"),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ragas": version("ragas"),
        "channel": "LangGraph in-process",
        "concurrency": 1,
        "active_settings": {name: getattr(settings, name) for name in active_settings},
        "prompt_sha256": {
            key: hashlib.sha256((path.read_text("utf-8") if path else default).encode()).hexdigest()
            for key, (path, default) in prompts.items()
        },
        "indexed_chunks_per_doc": counts,
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
    fixtures = {}
    eligible = []
    with (out / "turns.jsonl").open("x", encoding="utf-8") as log:
        for case in cases:
            agent = PASsistantAgent(app_factory=lambda **_: graph)
            turns = case["turns"] if split == "scenarios" else [case["user_input"]]
            for turn, question in enumerate(turns, 1):
                primary.clear()
                trace.clear()
                started = time.perf_counter()
                state = await agent.chat_with_state(question)
                record = {
                    "id": case["id"],
                    "turn": turn,
                    "session": agent.thread_id,
                    "question": question,
                    "response": state.draft_response,
                    "error": state.error,
                    "seconds": time.perf_counter() - started,
                    "intent": state.current_intent,
                    "resolved_query": state.resolved_query,
                    "graph_trace": state.graph_trace,
                    "retrieval_warning": state.retrieval_warning,
                    **trace,
                    "citations": [c.model_dump(mode="json") for c in state.citations],
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                if (
                    split != "scenarios"
                    and not state.error
                    and (state.draft_response or "").strip()
                ):
                    fixtures[case["id"]] = {
                        "response": state.draft_response,
                        "retrieved_contexts": [
                            c["text"] for c in trace.get("final_chunks", []) if c.get("text")
                        ],
                    }
                    eligible.append(case)
    if split != "scenarios":
        (out / "responses.json").write_text(json.dumps(fixtures, ensure_ascii=False), "utf-8")
        (out / "eligible.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in eligible), "utf-8"
        )
    print(f"Capture saved to {out}. See review.md.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--ocr-cache", type=Path, default=ROOT / "data/processed/ocr_cache")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Check files, PDF hashes, pages and spans offline")
    live = commands.add_parser("capture", help="Call the configured pipeline and save outputs")
    live.add_argument("--split", choices=SPLITS, required=True)
    live.add_argument("--out", type=Path, required=True, help="New directory for one attempt")
    args = parser.parse_args()
    check_inputs(args.pack, args.ocr_cache)
    if args.command == "capture":
        asyncio.run(capture(args.pack, args.split, args.out))


if __name__ == "__main__":
    main()
