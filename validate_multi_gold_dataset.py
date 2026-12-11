#!/usr/bin/env python3
"""Read-only structural/referential validation for the Bangla multi-gold benchmark.
Python 3.11+, standard library only. Does not establish semantic correctness.
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNK_RE = re.compile(r"(wiki_\d+)_chunk_\d+\Z")
QA_RE = re.compile(r"MG_([AC])_\d+\Z")
TYPES = {"alternative_evidence": "A", "complementary_evidence": "C"}
REQUIRED = {"qa_id", "question", "answer", "question_type", "gold_chunk_ids", "evidence_groups", "source"}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def invalid_constant(s):
    raise ValueError(f"Invalid JSON constant: {s}")


def parse(s):
    return json.loads(s, object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def nonempty(v):
    return isinstance(v, str) and bool(v.strip())


def normalized(s):
    return " ".join(unicodedata.normalize("NFC", s).split()).casefold()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "qa_pairs_multi_gold.json")
    ap.add_argument("--corpus", type=Path, default=ROOT / "bnwiki_chunks.jsonl")
    ap.add_argument("--expected-corpus-count", type=int, default=481510,
                    help="Expected corpus rows; 0 disables count check (for tests only).")
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "validation_outputs")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    issues = []
    stats = {"qa_instances": 0, "alternative_evidence": 0, "complementary_evidence": 0,
             "evidence_groups": 0, "gold_chunk_assignments": 0, "distinct_gold_chunks": 0,
             "corpus_rows": 0, "distinct_corpus_chunks": 0, "matched_gold_chunks": 0,
             "missing_gold_chunks": 0}
    hashes = {}
    refs = defaultdict(set)
    seen_ids, seen_questions, seen_pairs = {}, {}, set()
    per_type_gold = defaultdict(list)

    def issue(level, code, location, detail):
        issues.append(dict(severity=level, code=code, location=location, detail=detail))

    def err(code, loc, detail):
        issue("ERROR", code, loc, detail)

    def warn(code, loc, detail):
        issue("WARNING", code, loc, detail)

    def ids(value, loc):
        if not isinstance(value, list) or not value:
            err("INVALID_ID_LIST", loc, "Expected a nonempty array of chunk IDs.")
            return set()
        result = set()
        for v in value:
            if not isinstance(v, str) or not CHUNK_RE.fullmatch(v):
                err("INVALID_CHUNK_ID", loc, repr(v))
                continue
            if v in result:
                err("DUPLICATE_CHUNK_ID", loc, v)
            result.add(v)
            refs[v].add(loc)
        return result

    try:
        raw = args.dataset.read_bytes()
        hashes["dataset_sha256"] = hashlib.sha256(raw).hexdigest()
        data = parse(raw.decode("utf-8-sig"))
        if not isinstance(data, list) or not data:
            raise ValueError("Dataset must be a nonempty JSON array of QA objects.")
    except (OSError, UnicodeError, ValueError) as exc:
        err("DATASET_READ_OR_PARSE", str(args.dataset), str(exc))
        data = []

    stats["qa_instances"] = len(data)
    gold_union = set()
    print(f"Checking {len(data):,} QA records...")
    for i, obj in enumerate(data, 1):
        loc = f"record {i}"
        if not isinstance(obj, dict):
            err("INVALID_RECORD", loc, "Expected JSON object.")
            continue
        qid = obj.get("qa_id")
        if nonempty(qid):
            loc += f" ({qid})"
            if qid in seen_ids:
                err("DUPLICATE_QA_ID", loc, f"First seen at {seen_ids[qid]}")
            seen_ids.setdefault(qid, loc)
        missing = REQUIRED - obj.keys()
        if missing:
            err("MISSING_FIELDS", loc, ", ".join(sorted(missing)))
        qt = obj.get("question_type")
        if not isinstance(qt, str) or qt not in TYPES:
            err("INVALID_QUESTION_TYPE", loc, repr(qt))
            qt = None
        else:
            stats[qt] += 1
        match = QA_RE.fullmatch(qid) if isinstance(qid, str) else None
        if not match or (qt and match.group(1) != TYPES[qt]):
            err("INVALID_QA_ID", loc, f"Expected MG_A_<number> or MG_C_<number> matching question_type; got {qid!r}")
        for key in ("question", "answer", "source"):
            if not nonempty(obj.get(key)):
                err("INVALID_TEXT_FIELD", loc, key)
        if obj.get("source") != "wikipedia":
            err("INVALID_SOURCE", loc, repr(obj.get("source")))
        if nonempty(obj.get("question")):
            q = normalized(obj["question"])
            if q in seen_questions:
                warn("DUPLICATE_QUESTION", loc, f"Normalized question first seen at {seen_questions[q]}; review before evaluation.")
            seen_questions.setdefault(q, loc)
            if nonempty(obj.get("answer")):
                pair = (q, normalized(obj["answer"]))
                if pair in seen_pairs:
                    warn("DUPLICATE_QA", loc, "Same normalized question and answer already present.")
                seen_pairs.add(pair)
        gold = ids(obj.get("gold_chunk_ids"), loc + ".gold_chunk_ids")
        gold_union.update(gold)
        stats["gold_chunk_assignments"] += len(gold)
        if qt:
            per_type_gold[qt].append(len(gold))
        if len(gold) < 2:
            err("TOO_FEW_GOLD_CHUNKS", loc, "Multiple-gold record needs at least two distinct IDs.")
        groups = obj.get("evidence_groups")
        if not isinstance(groups, list) or not groups:
            err("INVALID_GROUPS", loc, "Expected nonempty evidence_groups array.")
            continue
        stats["evidence_groups"] += len(groups)
        if qt == "alternative_evidence" and len(groups) != 1:
            err("ALTERNATIVE_GROUP_COUNT", loc, "Expected exactly one evidence group.")
        if qt == "complementary_evidence" and len(groups) < 2:
            err("COMPLEMENTARY_GROUP_COUNT", loc, "Expected at least two evidence groups.")
        group_sets, facts = [], set()
        for j, g in enumerate(groups, 1):
            gloc = f"{loc}.evidence_groups[{j}]"
            if not isinstance(g, dict):
                err("INVALID_GROUP", gloc, "Expected object.")
                continue
            fact = g.get("fact")
            if not nonempty(fact):
                err("INVALID_FACT", gloc, "Expected nonempty fact string.")
            else:
                f = normalized(fact)
                if f in facts:
                    err("DUPLICATE_FACT", gloc, fact)
                facts.add(f)
            group_sets.append(ids(g.get("chunk_ids"), gloc + ".chunk_ids"))
        union = set().union(*group_sets)
        if union != gold:
            err("GOLD_GROUP_MISMATCH", loc, {"only_in_gold": sorted(gold-union), "only_in_groups": sorted(union-gold)})
        if qt == "alternative_evidence" and len(union) < 2:
            err("ALTERNATIVE_TOO_FEW", loc, "At least two alternative supporting chunks required.")
        if qt == "complementary_evidence" and len(group_sets) >= 2:
            common = set.intersection(*group_sets)
            if common:
                err("SINGLE_CHUNK_COVERS_ALL_GROUPS", loc, sorted(common))
            elif sum(map(len, group_sets)) > len(union):
                warn("OVERLAPPING_GROUPS", loc, "Some chunks support multiple groups; review if unintended.")
        # The finalized schema does not require doc_id. If supplied, check its consistency.
        if "doc_id" in obj:
            docs = {CHUNK_RE.fullmatch(c).group(1) for c in gold}
            if not isinstance(obj["doc_id"], str) or docs != {obj["doc_id"]}:
                err("QA_DOC_ID_MISMATCH", loc, {"doc_id": obj["doc_id"], "expected_doc_ids": sorted(docs)})

    stats["distinct_gold_chunks"] = len(gold_union)
    seen_corpus, found = set(), set()
    corpus_ok = False
    print(f"Streaming full corpus: {args.corpus}")
    try:
        h = hashlib.sha256()
        with args.corpus.open("rb") as fh:
            for lineno, raw_line in enumerate(fh, 1):
                h.update(raw_line)
                if not raw_line.strip():
                    continue
                stats["corpus_rows"] += 1
                loc = f"corpus line {lineno}"
                try:
                    row = parse(raw_line.decode("utf-8-sig" if lineno == 1 else "utf-8"))
                except (UnicodeError, ValueError) as exc:
                    err("CORPUS_PARSE", loc, str(exc))
                    continue
                if not isinstance(row, dict):
                    err("CORPUS_RECORD", loc, "Expected object.")
                    continue
                cid = row.get("chunk_id")
                m = CHUNK_RE.fullmatch(cid) if isinstance(cid, str) else None
                if not m:
                    err("CORPUS_CHUNK_ID", loc, repr(cid))
                    continue
                if cid in seen_corpus:
                    err("DUPLICATE_CORPUS_CHUNK_ID", loc, cid)
                seen_corpus.add(cid)
                if row.get("doc_id") != m.group(1):
                    err("CORPUS_DOC_ID_MISMATCH", loc, {"chunk_id": cid, "doc_id": row.get("doc_id")})
                if cid in refs:
                    found.add(cid)
                    if not nonempty(row.get("text")):
                        err("EMPTY_GOLD_CHUNK_TEXT", loc, cid)
                if stats["corpus_rows"] % 100000 == 0:
                    print(f"  {stats['corpus_rows']:,} corpus rows checked")
        hashes["corpus_sha256"] = h.hexdigest()
        corpus_ok = True
    except OSError as exc:
        err("CORPUS_READ", str(args.corpus), str(exc))
    stats["distinct_corpus_chunks"] = len(seen_corpus)
    stats["matched_gold_chunks"] = len(gold_union & found)
    stats["missing_gold_chunks"] = len(gold_union-found) if corpus_ok else None
    if corpus_ok:
        if args.expected_corpus_count and stats["corpus_rows"] != args.expected_corpus_count:
            err("CORPUS_COUNT_MISMATCH", str(args.corpus), f"Expected {args.expected_corpus_count}, got {stats['corpus_rows']}")
        for cid in sorted(refs.keys()-found):
            err("MISSING_CORPUS_CHUNK", cid, sorted(refs[cid]))
    for qt, counts in per_type_gold.items():
        stats[qt + "_mean_gold_chunks"] = sum(counts)/len(counts)
    errors = sum(x["severity"] == "ERROR" for x in issues)
    warnings = len(issues)-errors
    status = "FAIL" if errors else "PASS_WITH_WARNINGS" if warnings else "PASS"
    report = {"status": status, "dataset": str(args.dataset.resolve()), "corpus": str(args.corpus.resolve()),
              "statistics": stats, "hashes": hashes, "errors": errors, "warnings": warnings,
              "issue_counts": dict(Counter(x["code"] for x in issues)), "issues": issues,
              "scope": "Structural and referential validation only; semantic relevance, answer correctness and annotation completeness require human review."}
    json_path = args.output_dir / f"validation_results_{stamp}.json"
    txt_path = args.output_dir / f"validation_report_{stamp}.txt"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["MULTIPLE-GOLD DATASET VALIDATION", f"Status: {status}", f"Dataset: {args.dataset.resolve()}",
             f"Corpus: {args.corpus.resolve()}", "", *[f"{k}: {v}" for k,v in stats.items()],
             "", f"Errors: {errors}", f"Warnings: {warnings}", *[f"{k}: {v}" for k,v in hashes.items()],
             "", report["scope"], "", "ISSUES:"]
    lines.extend(f"{x['severity']} | {x['code']} | {x['location']} | {x['detail']}" for x in issues)
    if not issues:
        lines.append("None.")
    txt_path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines[:6+len(stats)]))
    print(f"Errors: {errors} | Warnings: {warnings}")
    print(f"Report: {txt_path}\nDetails: {json_path}")
    if errors:
        print("VALIDATION FAILED: resolve errors before retrieval experiments.")
    elif warnings:
        print("VALIDATION PASSED WITH WARNINGS: review flagged records before freezing dataset.")
    else:
        print("VALIDATION PASSED: structural and referential checks complete.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
