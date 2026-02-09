#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()

    total = 0
    correct = 0
    skipped = 0
    error_lines = 0

    with open(args.pred, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    # 支持 JSON 数组或 JSONL
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            data = [data]
    else:
        data = [json.loads(line) for line in raw.split("\n") if line.strip()]

    for obj in data:
        if "error" in obj:
            error_lines += 1
            continue
        gt = obj.get("gt", obj.get("answer"))
        pred = obj.get("pred", obj.get("prediction"))
        if not gt or not pred:
            skipped += 1
            continue
        total += 1
        if str(gt).strip().upper() == str(pred).strip().upper():
            correct += 1

    acc = correct / total if total else 0.0
    print(json.dumps({
        "total_scored": total,
        "correct": correct,
        "accuracy": acc,
        "skipped": skipped,
        "error_lines": error_lines
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()