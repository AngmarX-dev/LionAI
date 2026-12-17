"""Convert architecture Mermaid records into a cautious LionAI auxiliary tree corpus."""
from __future__ import annotations
import gzip, hashlib, json, re
from collections import Counter
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "holdout")
REQUIRED_FIELDS = {"id","domain","style","cloud","target_complexity","constraints","nodes","edges","diagram_type","mermaid"}
HEADER_RE = re.compile(r"^(?:flowchart|graph)\s+(?:TB|TD|BT|RL|LR)\b", re.IGNORECASE)
EDGE_RE = re.compile(r"-->|---|==>|-\.->|--[xo]")
NODE_RE = re.compile(r"(?m)^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*(?:\[\s*([^\]]+)\s*\]|\(\s*([^)]+)\s*\)|\{\s*([^}]+)\s*\})")
SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")
MAX_MERMAID_CHARS, MAX_NODES, MAX_EDGES = 100_000, 300, 500

def _slug(value: str, fallback: str) -> str:
    return SAFE_SLUG_RE.sub("-", value.lower()).strip("-")[:48].strip("-") or fallback

def _split_for_id(record_id: Any) -> str:
    bucket = int.from_bytes(hashlib.sha256(f"lionai-architecture-v1:{record_id}".encode()).digest()[:8], "big") % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "holdout")

def _extract_components(mermaid: str) -> list[str]:
    labels, seen = [], set()
    for match in NODE_RE.finditer(mermaid):
        label = next((value for value in match.groups()[1:] if value), "")
        label = re.sub(r"\s+", " ", label).strip()
        label = re.sub(r"<[^>]*>", " ", label)
        label = re.sub(r"\s+", " ", label).strip(" \t\r\n\"'")
        if not label or len(label) > 100: continue
        if label.casefold() not in seen:
            seen.add(label.casefold()); labels.append(label)
        if len(labels) >= MAX_NODES: break
    return labels

def _validate_record(row: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(row, dict): return None, "record_not_object"
    missing = sorted(REQUIRED_FIELDS - row.keys())
    if missing: return None, "missing_fields:" + ",".join(missing)
    if not isinstance(row["id"], (str, int)): return None, "invalid_id"
    for field in ("domain","style","cloud","target_complexity","diagram_type","mermaid"):
        if not isinstance(row[field], str) or not row[field].strip(): return None, f"invalid_{field}"
    if not isinstance(row["constraints"], list) or not all(isinstance(x,str) and x.strip() for x in row["constraints"]):
        return None, "invalid_constraints"
    if not isinstance(row["nodes"], int) or not 1 <= row["nodes"] <= MAX_NODES: return None, "invalid_node_count"
    if not isinstance(row["edges"], int) or not 0 <= row["edges"] <= MAX_EDGES: return None, "invalid_edge_count"
    mermaid = row["mermaid"].strip()
    if len(mermaid) > MAX_MERMAID_CHARS: return None, "mermaid_too_large"
    if mermaid.lower().startswith("mermaid\n"): mermaid = mermaid.split("\n",1)[1].lstrip()
    first = next((line.strip() for line in mermaid.splitlines() if line.strip()), "")
    if not HEADER_RE.match(first): return None, "invalid_or_prose_contaminated_mermaid_header"
    if not EDGE_RE.search(mermaid): return None, "no_recognized_relationship"
    if row["diagram_type"].strip().lower() not in {"flowchart lr","flowchart tb","graph lr","graph tb","graph td","mermaid"}:
        return None, "unsupported_or_corrupt_diagram_type"
    cleaned = dict(row); cleaned["mermaid"] = mermaid
    return cleaned, None

def _target_tree(row: dict[str, Any], components: list[str]) -> str:
    name = f"{_slug(row['domain'],'software')}-{_slug(row['style'],'architecture')}-architecture-docs"
    paths = {("README.md","file"),("docs","directory"),("docs/architecture-overview.md","file"),("docs/constraints.md","file"),
             ("architecture/diagram.mmd","file"),("architecture/components","directory"),("architecture/flows","directory")}
    for i,label in enumerate(components,1):
        paths.add((f"architecture/components/{i:03d}-{_slug(label,'component')}.md","file"))
    return json.dumps({"project_name":name,"summary":f"Documentation scaffold for a {row['style']} architecture in the {row['domain']} domain, targeting {row['cloud']} deployment.",
                       "files":[{"path":p,"kind":k} for p,k in sorted(paths)]},ensure_ascii=False,separators=(",",":"))

def _make_prompt(row: dict[str, Any], components: list[str]) -> str:
    return ("Create a documentation-focused project file tree (paths and file/directory kinds only; do not generate source-code contents). "
            f"Domain: {row['domain']}. Architecture style: {row['style']}. Deployment: {row['cloud']}. "
            f"Complexity: {row['target_complexity']}. Constraints: {'; '.join(row['constraints'])}. "
            f"Diagram components: {', '.join(components[:40])}. "
            "Include architecture documentation, a Mermaid diagram, constraint documentation, and separate component documentation files. "
            "Return the LionAI JSON schema with project_name, summary, and files.")

def convert_jsonl(input_path: str | Path, output_dir: str | Path, *, weak_sampling_weight: float = 0.1) -> dict[str, Any]:
    if not isinstance(weak_sampling_weight,(int,float)) or weak_sampling_weight <= 0:
        raise ValueError("weak_sampling_weight must be positive")
    output = Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    split_rows = {name:[] for name in SPLITS}; quarantine=[]; seen=set()
    stats=Counter(); styles=Counter(); domains=Counter()
    with Path(input_path).open("r",encoding="utf-8") as handle:
        for line_no,line in enumerate(handle,1):
            if not line.strip(): continue
            stats["records_seen"] += 1
            try: raw=json.loads(line)
            except json.JSONDecodeError:
                quarantine.append({"line":line_no,"reason":"invalid_json","raw":line[:2000]}); stats["quarantined"]+=1; continue
            row,error=_validate_record(raw)
            if error:
                quarantine.append({"line":line_no,"id":raw.get("id") if isinstance(raw,dict) else None,"reason":error})
                stats["quarantined"]+=1; continue
            rid=str(row["id"])
            if rid in seen:
                quarantine.append({"line":line_no,"id":rid,"reason":"duplicate_id"}); stats["quarantined"]+=1; continue
            seen.add(rid); components=_extract_components(row["mermaid"])
            if not components:
                quarantine.append({"line":line_no,"id":rid,"reason":"no_extractable_components"}); stats["quarantined"]+=1; continue
            split=_split_for_id(rid)
            sample={"prompt":_make_prompt(row,components),"target":_target_tree(row,components),
                    "metadata":{"source":"autoshift/Technical-Architectures-Large","source_record_id":rid,
                    "source_group_id":f"architecture-mermaid-{rid}","source_project_id":f"architecture-mermaid-{rid}",
                    "dataset_source":"architecture_mermaid_derived","primary_language":"unknown",
                    "category_signal":"architecture_documentation","architecture_style":row["style"],
                    "domain":row["domain"],"deployment":row["cloud"],"complexity":row["target_complexity"],
                    "declared_nodes":row["nodes"],"declared_edges":row["edges"],"extracted_components":len(components),
                    "sampling_weight":float(weak_sampling_weight),"split":split,"derived_target":True,
                    "target_scope":"documentation_tree_not_implementation_tree"}}
            split_rows[split].append(sample); stats["accepted"]+=1; styles[row["style"]]+=1; domains[row["domain"]]+=1
    for split,rows in split_rows.items():
        with gzip.open(output/f"{split}.jsonl.gz","wt",encoding="utf-8",newline="\n") as out:
            for row in sorted(rows,key=lambda x:x["metadata"]["source_record_id"]):
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
    (output/"quarantine.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in quarantine),encoding="utf-8")
    report={"schema_version":1,"source":"autoshift/Technical-Architectures-Large/dataset_1.jsonl",
            "target_format":"LionAI prompt/target JSONL; target.files contains path/kind only",
            "warning":"Derived documentation scaffolds are auxiliary weak supervision, not authoritative implementation trees.",
            "sampling_weight":float(weak_sampling_weight),"counts":{"records_seen":stats["records_seen"],"accepted":stats["accepted"],"quarantined":stats["quarantined"]},
            "split_counts":{k:len(v) for k,v in split_rows.items()},"domains":dict(sorted(domains.items())),
            "architecture_styles":dict(sorted(styles.items())),
            "quarantine_reasons":dict(Counter(x["reason"] for x in quarantine)),
            "training_integration":"Use as weak-dir input to build_dataset_mixture.py; keep low sampling weight."}
    (output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report
