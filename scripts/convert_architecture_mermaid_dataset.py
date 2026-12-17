from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lionai.data.architecture_mermaid_dataset import convert_jsonl

def main() -> None:
    parser=argparse.ArgumentParser(description="Convert Mermaid architecture records into a LionAI auxiliary dataset.")
    parser.add_argument("--input",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--sampling-weight",type=float,default=0.1)
    args=parser.parse_args()
    print(json.dumps(convert_jsonl(args.input,args.output_dir,weak_sampling_weight=args.sampling_weight),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
