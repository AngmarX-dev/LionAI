import gzip, json
from lionai.data.architecture_mermaid_dataset import convert_jsonl

def row(record_id=1, diagram_type="flowchart LR", mermaid=None):
    return {"id":record_id,"domain":"Media","style":"CQRS","cloud":"AWS","target_complexity":"Medium",
            "constraints":["Rate limiting","Audit logging"],"nodes":3,"edges":2,"diagram_type":diagram_type,
            "mermaid":mermaid or "flowchart LR\n Web[Web UI] --> API[API Gateway]\n API --> DB[(Database)]"}

def test_valid_record_becomes_lionai_tree(tmp_path):
    src=tmp_path/"src.jsonl"; src.write_text(json.dumps(row())+"\n",encoding="utf-8")
    report=convert_jsonl(src,tmp_path/"out")
    assert report["counts"]["accepted"]==1
    split=next(k for k,v in report["split_counts"].items() if v)
    with gzip.open(tmp_path/"out"/f"{split}.jsonl.gz","rt",encoding="utf-8") as f: sample=json.loads(f.readline())
    target=json.loads(sample["target"])
    assert set(target)=={"project_name","summary","files"}
    assert any(x["path"]=="architecture/diagram.mmd" for x in target["files"])
    assert sample["metadata"]["target_scope"]=="documentation_tree_not_implementation_tree"
    assert sample["metadata"]["sampling_weight"]==0.1

def test_prose_contaminated_diagram_is_quarantined(tmp_path):
    src=tmp_path/"src.jsonl"; src.write_text(json.dumps(row(2,"DR?","DR? produce mermaid only"))+"\n",encoding="utf-8")
    report=convert_jsonl(src,tmp_path/"out")
    assert report["counts"].get("accepted",0)==0 and report["counts"].get("quarantined",0)==1
    assert "invalid_or_prose_contaminated_mermaid_header" in (tmp_path/"out"/"quarantine.jsonl").read_text()

def test_mermaid_prefix_is_normalized(tmp_path):
    src=tmp_path/"src.jsonl"; src.write_text(json.dumps(row(3,"flowchart LR","mermaid\nflowchart LR\n A[One] --> B[Two]"))+"\n",encoding="utf-8")
    assert convert_jsonl(src,tmp_path/"out")["counts"]["accepted"]==1

def test_duplicate_ids_are_quarantined(tmp_path):
    src=tmp_path/"src.jsonl"; src.write_text(json.dumps(row(4))+"\n"+json.dumps(row(4))+"\n",encoding="utf-8")
    report=convert_jsonl(src,tmp_path/"out")
    assert report["counts"]["accepted"]==1
    assert report["quarantine_reasons"]["duplicate_id"]==1

def test_split_is_deterministic(tmp_path):
    src=tmp_path/"src.jsonl"; src.write_text(json.dumps(row(5))+"\n",encoding="utf-8")
    assert convert_jsonl(src,tmp_path/"a")["split_counts"]==convert_jsonl(src,tmp_path/"b")["split_counts"]

def test_weight_must_be_positive(tmp_path):
    src=tmp_path/"src.jsonl"; src.write_text(json.dumps(row())+"\n",encoding="utf-8")
    try: convert_jsonl(src,tmp_path/"out",weak_sampling_weight=0)
    except ValueError as exc: assert "positive" in str(exc)
    else: raise AssertionError("Expected ValueError")
