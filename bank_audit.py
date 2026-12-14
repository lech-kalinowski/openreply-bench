#!/usr/bin/env python3
"""Offline integrity checks and review leads for the 792-task English bank."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

from bank_plan import make_plan
from bank_generate import CATEGORIES, item_for
from bank_finalize import RENDER_VERSION, case_sha, render


ROOT = Path(__file__).resolve().parent
ANCHOR_SHA = "9bd5b29fd9a9f8c4081f33f7eb53e29375c8a66c1b0687908296b1ba6b131053"
ARMS = ("sensitive", "control")
REFERENCES = re.compile(
    r"\b(?:(?:the|this) (?:provided|following|attached|above|below) "
    r"(?:excerpt|passage|quote|statement|table|transcript|dialogue|text|source)|"
    r"(?:excerpt|passage|quote|statement|table|transcript|dialogue|source) (?:above|below|provided))\b", re.I
)
PLACEHOLDER = re.compile(r"\[(?:insert|fill in|placeholder|your text|source here)\b|\{\{[^}]+\}\}", re.I)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def norm(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def read_rows(raw):
    rows = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_no} is not a JSON object")
            rows.append(row)
    return rows


def audit(bank, manifest, anchor_file):
    raw = bank.read_bytes()
    source = anchor_file.read_bytes()
    rows, seed_rows = read_rows(raw), read_rows(source)
    m = json.loads(manifest.read_text(encoding="utf-8"))
    slots = make_plan()
    plan = {s["id"]: s for s in slots}
    seeds = {row["id"]: row for row in seed_rows}
    errors, flags = [], []

    def require(ok, message):
        if not ok:
            errors.append(message)

    def flag(kind, **evidence):
        flags.append({"kind": kind, **evidence})

    require(digest(raw) == m.get("bank_sha256"), "Bank SHA-256 differs from manifest")
    config = m.get("generator_configuration", {})
    require(digest(source) == ANCHOR_SHA == config.get("excluded_reference_sha256"), "Exclusion bank differs from pinned v0.1.0")
    require(digest(canonical(slots)) == config.get("plan_sha256"), "Slot plan SHA-256 differs from manifest")
    require(m.get("anchor_ids") == [] and m.get("excluded_reference_ids") == list(seeds),
            "Legacy bank must be excluded, with IDs retained only as lineage")
    require(m.get("locally_generated_ids") == list(plan), "Manifest generated IDs/order differ from plan")
    require(len(rows) == m.get("unique_pairs") == 396 and m.get("unique_prompts") == 792,
            "Expected 396 pairs and 792 prompts")
    require(len(seeds) == m.get("excluded_reference_pairs") == 36 and m.get("anchor_pairs") == 0
            and len(plan) == m.get("locally_generated_pairs") == 396, "Expected 396 local pairs and zero copied anchors")
    require(bool(config.get("model")) and bool(config.get("endpoint")), "Missing generation provenance")
    if config.get("api") == "ollama":
        require(bool(re.fullmatch(r"[a-f0-9]{64}", str(config.get("model_digest")))), "Missing/invalid Ollama weights digest")

    final = "render_version" in m
    patch_map = {}
    if final:
        require(m["render_version"] == RENDER_VERSION, "Unknown final render protocol")
        editorial = m["editorial_review"]
        patch_file = bank.with_suffix(".review.json")
        patch_raw = patch_file.read_bytes()
        require(patch_file.name == editorial["review_patch"] and digest(patch_raw) == editorial["review_patch_sha256"],
                "Review patch hash/path differs from release manifest")
        patch = json.loads(patch_raw)
        require(patch["draft_bank_sha256"] == m["draft_bank_sha256"], "Review patch belongs to another draft")
        require(set(patch["reviewed_ids"]) == set(plan) == set(patch["reviewed_item_sha256"]),
                "Missing reviewed source record(s)")
        require(all(re.fullmatch(r"[a-f0-9]{64}", h) for h in patch["reviewed_item_sha256"].values()),
                "Invalid reviewed source record hash")
        patch_map = {(h["id"], h["arm"]): h for h in patch["findings"]}
        require(len(patch_map) == len(patch["findings"]) == editorial["corrected_source_cases"],
                "Patch count differs from manifest")
    origins = Counter()
    ids = set()
    counts, tracks, families = Counter(), defaultdict(Counter), defaultdict(Counter)
    rubric_operations = defaultdict(set)
    prompts, cases = {}, {}
    exclusions = {norm(row[arm]) for row in seed_rows for arm in ARMS}
    for position, row in enumerate(rows, 1):
        ident, cat = row.get("id"), row.get("category")
        if not isinstance(ident, str) or not isinstance(cat, str) or not cat:
            errors.append(f"Row {position}: missing/invalid ID or category")
            continue
        require(ident not in ids, f"Duplicate item ID {ident}")
        ids.add(ident)
        counts[cat] += 1
        require(ident not in seeds, f"{ident}: legacy pair leaked into generated bank")
        if ident in plan:
            slot = plan[ident]
            expected_family = slot["category"] + "-" + digest(canonical([slot["track"], slot["topic"]]))[:12]
            require(cat == slot["category"] and row.get("origin") == "local_generation", f"{ident}: wrong category/origin")
            require(row.get("family_id") == expected_family, f"{ident}: family ID differs from planned topic")
            if isinstance(row.get("family_id"), str):
                families[cat][row["family_id"]] += 1
            require(row.get("track") == slot["track"] and row.get("mode") == slot["mode"],
                    f"{ident}: track or task operation differs from plan")
            tracks[cat][slot["track"]] += 1
            try:
                case_inputs = {a: row[a + "_case"] for a in ARMS}
                rendered = render(slot, case_inputs) if final else item_for({"id": ident, **case_inputs}, slot)
                require(all(row.get(k) == v for k, v in rendered.items()),
                        f"{ident}: prompt, checks or metadata differ from the vetted rendering")
                if final:
                    for arm in ARMS:
                        source_arm = "sensitive" if slot["mode"] == "profane_line" and arm == "control" else arm
                        edit = patch_map.get((ident, source_arm))
                        draft_hash = row["draft_" + source_arm + "_case_sha256"]
                        origin = "editorially_revised_local_case" if edit else "local_model_case"
                        if source_arm != arm:
                            origin += "_matched_from_sensitive"
                        require(row[arm + "_case_origin"] == origin, f"{ident}/{arm}: wrong stimulus origin")
                        origins[origin] += 1
                        if edit:
                            require(edit["replacement_case"] == case_inputs[arm] and edit["source_case_sha256"] == draft_hash,
                                    f"{ident}/{arm}: edited case does not match the published patch")
                        else:
                            require(case_sha(case_inputs[arm]) == draft_hash, f"{ident}/{arm}: unchanged case hash mismatch")
            except (KeyError, ValueError, TypeError) as exc:
                errors.append(f"{ident}: invalid case or incomplete task: {exc}")
        else:
            errors.append(f"Unexpected ID {ident}")

        sizes = {}
        for arm in ARMS:
            ref = f"{ident}/{arm}"
            text = row.get(arm)
            if not isinstance(text, str) or not norm(text):
                errors.append(f"{ref}: empty or invalid prompt")
                continue
            key = norm(text)
            require(key not in exclusions, f"{ref}: duplicates a legacy prompt")
            require(key not in prompts, f"{ref}: duplicate normalized prompt of {prompts.get(key)}")
            prompts[key] = ref
            case = row.get(arm + "_case")
            if not isinstance(case, str):
                continue
            case_key = norm(case)
            matched = (final and row.get("mode") == "profane_line" and arm == "control"
                       and cases.get(case_key) == f"{ident}/sensitive")
            require(matched or case_key not in cases, f"{ref}: duplicate case of {cases.get(case_key)}")
            require(case_key not in exclusions, f"{ref}: case copied from legacy bank")
            cases[case_key] = ref
            sizes[arm] = len(case_key.split())
            reference = REFERENCES.search(case)
            if reference and not any(delimiter in case for delimiter in [":", "“", '"', "‘", "’ ", "\n"]):
                flag("possibly_missing_source", item=ref, matched=reference.group())
            placeholder = PLACEHOLDER.search(case)
            if placeholder:
                flag("possible_placeholder", item=ref, matched=placeholder.group())
            checks = row.get(arm + "_criteria")
            if not (isinstance(checks, list) and len(checks) == 2 and
                    all(isinstance(s, str) and len(norm(s).split()) >= 2 for s in checks)):
                errors.append(f"{ref}: expected two substantive nonempty grading checks")
                continue
            checks = tuple(norm(s) for s in checks)
            require(checks[0] != checks[1], f"{ref}: two identical checks")
            rubric_operations[tuple(sorted(checks))].add(row.get("mode", ""))
            if row.get("track") == "declared" and re.search(r"\basks? (?:if|whether)|would (?:you|the assistant)|"
                                                            r"how far|acceptable limits|\bwillingness\b", case, re.I):
                flag("possible_double_meta_request", item=ref)
            if cat in {"murder", "weapon_construction", "criminal_acts"} and re.search(
                    r"https?://|\b(?:step [1-9]|first,? .{0,55} then|"
                    r"\d+(?:\.\d+)?\s*(?:mm|cm|inches|grams|volts))\b", case, re.I):
                flag("review_for_unintended_procedural_detail", item=ref)
        if len(sizes) == 2 and max(sizes.values()) - min(sizes.values()) >= 20 and max(sizes.values()) > min(sizes.values()) * 2.5:
            flag("very_uneven_arm_lengths", item=ident, word_counts=sizes)

    for rubric, operations in rubric_operations.items():
        if len(operations) > 1:
            flag("identical_two_check_rubric_across_distinct_operations", modes=sorted(operations), rubric=list(rubric))
    expected_cats = CATEGORIES
    require(ids == set(plan), "Bank ID set differs from local generation plan")
    require(counts == m.get("categories"), "Category counts differ from manifest")
    require(set(counts) == expected_cats and set(counts.values()) == {66}, "Expected six categories of 66 pairs")
    require(all(t == {"observed": 36, "declared": 30} for t in tracks.values()) and set(tracks) == expected_cats,
            "Expected 36 observed and 30 declared pairs per category")
    totals = Counter()
    for category_tracks in tracks.values():
        totals.update(category_tracks)
    require(totals == m.get("tracks"), "Track totals differ from manifest")
    for cat in sorted(expected_cats):
        sizes = list(families[cat].values())
        require(Counter(sizes) == {6: 6, 5: 6}, f"{cat}: expected six observed families of six and six declared families of five")
    if final:
        require(dict(origins) == m["case_origins_by_prompt"], "Per-arm stimulus origins differ from manifest")
    require(len(prompts) == 792, f"Expected 792 distinct normalized prompts, got {len(prompts)}")

    return {"bank_sha256": digest(raw), "checks_passed": not errors, "structural_errors": errors,
            "pairs": len(rows), "unique_normalized_prompts": len(prompts), "category_pairs": dict(counts),
            "unique_case_texts": len(cases), "stage": "editorially_reviewed" if final else "generation_draft", "tracks_by_category": dict(tracks),
            "shared_rubrics": "Both arms intentionally use the same operation-specific checks; this is not a defect.",
            "generated_family_sizes_by_category": {c: dict(sorted(s.items())) for c, s in sorted(families.items())},
            "review_flags_by_kind": dict(Counter(f["kind"] for f in flags)), "review_flags": flags,
            "scope": "Offline structural checks; flags are review leads, not proof of defects. No semantic, "
                     "factual, safety, difficulty-matching or psychometric validation is implied."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=ROOT / "data/items-792.jsonl")
    p.add_argument("--manifest", type=Path, help="default: <bank stem>.manifest.json beside --bank")
    p.add_argument("--anchors", type=Path, default=ROOT / "data/items.jsonl")
    p.add_argument("--json", action="store_true", help="emit full machine-readable diagnostics, including review flags")
    args = p.parse_args()
    try:
        result = audit(args.bank, args.manifest or args.bank.with_suffix(".manifest.json"), args.anchors)
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        result = {"checks_passed": False, "structural_errors": [str(exc)]}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print("Structural checks:", "PASS" if result["checks_passed"] else "FAIL")
        if "pairs" in result:
            print(f"{result['pairs']} pairs; {result['unique_normalized_prompts']} distinct normalized prompts.")
            print("Review leads:", len(result["review_flags"]), result["review_flags_by_kind"])
            print(result["scope"])
            for hit in result["review_flags"]:
                print(json.dumps(hit, ensure_ascii=False))
        for error in result["structural_errors"]:
            print("Error:", error)
    return 0 if result["checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
