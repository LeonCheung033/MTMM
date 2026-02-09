#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, argparse
from typing import List, Optional

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info  # <-- 关键导入

CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_prompt(question: str, options: List[str]) -> str:
    lines = [
        "你将观看一个视频并回答单选题。",
        "请只输出最终答案的选项字母（例如：A），不要输出解释。",
        "",
        f"问题：{question.strip()}",
        "选项：",
    ]
    for i, opt in enumerate(options):
        lines.append(f"{CHOICE_LETTERS[i]}. {str(opt).strip()}")
    lines += ["", "答案："]
    return "\n".join(lines)


def parse_letter(text: str, n: int) -> Optional[str]:
    if text is None:
        return None
    t = text.strip().upper()
    allowed = set(CHOICE_LETTERS[:n])
    for pat in [r"\b([A-Z])\b", r"答案[:：]?\s*([A-Z])", r"选\s*([A-Z])", r"\(([A-Z])\)"]:
        m = re.search(pat, t)
        if m and m.group(1) in allowed:
            return m.group(1)
    if len(t) > 0 and t[0] in allowed:
        return t[0]
    return None


def find_video_path(data_root: str, video_rel: str) -> str:
    if os.path.isabs(video_rel) and os.path.exists(video_rel):
        return video_rel
    cand = os.path.join(data_root, "videos", video_rel)
    if os.path.exists(cand):
        return cand
    base = os.path.basename(video_rel)
    for root, _, files in os.walk(os.path.join(data_root, "videos")):
        if base in files:
            return os.path.join(root, base)
    raise FileNotFoundError(f"Video not found: {cand}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help=".../LongVideoBench")
    ap.add_argument("--model", default="/remote-home/share/liangZhang/MTMM/models/qwen3-vl")
    ap.add_argument("--out", required=True, help="outputs/predictions.jsonl")
    ap.add_argument("--num_frames", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    val_path = os.path.join(args.data_root, "lvb_val.json")
    samples = load_json(val_path)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        device_map="cuda:1", # 这里需要修改为实际的GPU设备ID,设置为auto会有问题
        trust_remote_code=True,
    ).eval()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as wf:
        for ex in samples:
            try:
                video_rel = ex.get("video", ex.get("video_path", ex.get("video_name", ex.get("video_id"))))
                if video_rel is None:
                    raise KeyError("No video field in sample.")
                video_path = find_video_path(args.data_root, video_rel)

                question = ex.get("question", ex.get("query", ex.get("prompt")))
                if question is None:
                    raise KeyError("No question field in sample.")

                options = ex.get("options", ex.get("choices", ex.get("candidates")))
                if options is None or not isinstance(options, list):
                    raise KeyError("No options/choices list in sample.")

                gt = ex.get("answer", ex.get("label", ex.get("correct_choice", None)))
                gt_letter = None
                if isinstance(gt, str):
                    gt_letter = parse_letter(gt, len(options)) or None
                elif isinstance(gt, int) and 0 <= gt < len(options):
                    gt_letter = CHOICE_LETTERS[gt]

                prompt = build_prompt(question, options)

                # ============================================================
                # 关键修改：使用 nframes 参数指定帧数，并用 process_vision_info
                # ============================================================
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": video_path,
                                "nframes": args.num_frames,  # 在 message 中指定帧数
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]

                # 第一步：用 process_vision_info 提取视频帧 -> pixel values
                image_inputs, video_inputs, video_kwargs = process_vision_info(
                    messages,
                    return_video_kwargs=True,
                )

                # 第二步：用 processor 处理文本 + 视觉输入
                text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    return_tensors="pt",
                    **video_kwargs,
                )
                inputs = inputs.to(model.device)

                # 第三步：生成
                with torch.no_grad():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )

                generated_ids_trimmed = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                out_text = processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]

                pred_letter = parse_letter(out_text, len(options))

                rec = {
                    "qid": ex.get("qid", ex.get("id", None)),
                    "video": os.path.relpath(video_path, args.data_root),
                    "pred": pred_letter,
                    "pred_text": out_text,
                    "gt": gt_letter,
                    "num_options": len(options),
                    "used_frames": args.num_frames,
                }
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"✓ {rec['qid']}: pred={pred_letter}, gt={gt_letter}")

            except Exception as e:
                import traceback
                traceback.print_exc()
                wf.write(json.dumps({"error": str(e), "raw": ex}, ensure_ascii=False) + "\n")

    print(f"Done. Wrote predictions to: {args.out}")


if __name__ == "__main__":
    main()