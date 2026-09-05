from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from training.openforensics_archive_mapping import immutable_write, list_remote_members, load_archive_specs


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose OpenForensics annotation paths against remote ZIP central directories only.")
    parser.add_argument("--selection-csv", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument("--report-markdown", required=True, type=Path)
    args = parser.parse_args()
    with args.selection_csv.open(newline="", encoding="utf-8") as handle:
        selected = list(csv.DictReader(handle))
    specs = load_archive_specs(args.config)
    members, budgets = {}, {}
    for spec in specs:
        members[spec.name], budgets[spec.name] = list_remote_members(spec)
    locations: dict[str, list[str]] = defaultdict(list)
    basename_locations: dict[str, list[tuple[str, str]]] = defaultdict(list)
    prefixes = Counter()
    for archive_name, index in members.items():
        for name in index:
            locations[name].append(archive_name)
            basename_locations[Path(name).name].append((archive_name, name))
            prefixes[str(Path(name).parent).replace("\\", "/")] += 1
    exact, missing, ambiguous, basename_candidates = 0, [], [], []
    for row in selected:
        path = row["file_name"]
        found = locations.get(path, [])
        if len(found) == 1:
            exact += 1
        elif len(found) > 1:
            ambiguous.append(path)
        else:
            missing.append(path)
            candidates = basename_locations.get(Path(path).name, [])
            if candidates:
                basename_candidates.append({"annotation_path": path, "archive_name": candidates[0][0], "member_path": candidates[0][1], "candidate_count": len(candidates)})
    duplicate_members = sorted(name for name, found in locations.items() if len(found) > 1)
    report = {"report_version": "1.0", "status": "pass" if exact == len(selected) and not ambiguous else "blocked", "selected_rows": len(selected), "archive_member_counts": {name: len(index) for name, index in sorted(members.items())}, "exact_match_count": exact, "basename_candidate_count": len(basename_candidates), "missing_selected_paths": missing, "ambiguous_selected_paths": ambiguous, "basename_candidates": basename_candidates[:20], "example_annotation_path": missing[0] if missing else "", "corresponding_zip_path_candidate": basename_candidates[0]["member_path"] if basename_candidates else "", "common_zip_path_prefixes": [{"prefix": prefix, "count": count} for prefix, count in prefixes.most_common(20)], "archive_coverage_by_selected_file_count": {spec.name: sum(1 for row in selected if len(locations.get(row["file_name"], [])) == 1 and locations[row["file_name"]][0] == spec.name) for spec in specs}, "duplicate_member_names_across_archives": duplicate_members[:20], "duplicate_member_name_count": len(duplicate_members), "total_metadata_bytes": sum(budget.metadata_bytes for budget in budgets.values()), "total_metadata_requests": sum(budget.requests for budget in budgets.values()), "member_content_read": False}
    markdown = "\n".join(["# OpenForensics Archive Path Diagnostic", "", f"- Status: **{report['status']}**", f"- Exact matches: {exact}/{len(selected)}", f"- Basename candidates: {len(basename_candidates)}", f"- Missing selected paths: {len(missing)}", f"- Ambiguous selected paths: {len(ambiguous)}", f"- Example annotation path: `{report['example_annotation_path']}`", f"- ZIP path candidate: `{report['corresponding_zip_path_candidate']}`", f"- Metadata requests: {report['total_metadata_requests']}", f"- Metadata bytes: {report['total_metadata_bytes']}", f"- Member content read: {report['member_content_read']}", "", "## Common ZIP Prefixes", ""] + [f"- `{item['prefix']}`: {item['count']}" for item in report["common_zip_path_prefixes"]] + [""])
    immutable_write({args.report_json: (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(), args.report_markdown: markdown.encode()})
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
