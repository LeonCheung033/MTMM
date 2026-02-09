#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LongVideoBench 评测 - RAG 方案，通过 vLLM OpenAI-compatible API 调用 Qwen3-VL.
视频经 CLIP 检索得到相关片段后，将片段帧以 base64 传入 vLLM 进行问答。
前置条件: 先启动 vLLM 服务 (如 bash serve_qwen3vl_vllm.sh)，pip install openai clip torch Pillow opencv-python
"""

import os, re, json, argparse, base64, io, numpy as np
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

import torch
import clip
from PIL import Image
from openai import OpenAI

CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

@dataclass
class VideoSegment:
    start_time: float
    end_time: float
    frames: List[Image.Image]
    subtitle_text: str = ""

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

    # 常见模式
    for pat in [r"\b([A-Z])\b", r"答案[:：]?\s*([A-Z])", r"选\s*([A-Z])", r"\(([A-Z])\)"]:
        m = re.search(pat, t)
        if m and m.group(1) in allowed:
            return m.group(1)

    if len(t) > 0 and t[0] in allowed:
        return t[0]
    return None

def extract_video_segments(video_path: str, num_segments: int = 5, frames_per_segment: int = 16):
    """Extract key segments from video for RAG"""
    try:
        import cv2

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        segment_duration = duration / num_segments
        segments = []

        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, duration)

            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            frames = []
            frame_count = 0
            target_frames = min(frames_per_segment, end_frame - start_frame)

            while frame_count < target_frames and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(pil_frame)
                frame_count += 1

                # Skip frames to distribute evenly across segment
                if frame_count < target_frames:
                    frames_to_skip = (end_frame - start_frame) // target_frames
                    cap.set(cv2.CAP_PROP_POS_FRAMES,
                           cap.get(cv2.CAP_PROP_POS_FRAMES) + frames_to_skip - 1)

            if frames:
                segment = VideoSegment(
                    start_time=start_time,
                    end_time=end_time,
                    frames=frames
                )
                segments.append(segment)

        cap.release()
        return segments
    except ImportError:
        print("OpenCV not available, using dummy segment extraction")
        # Fallback implementation
        return [VideoSegment(0, 1, [])]  # Placeholder

def embed_frames(frames: List[Image.Image], clip_model, preprocess) -> torch.Tensor:
    """Create embeddings for frames using CLIP"""
    if not frames:
        return torch.zeros(512)  # Dummy embedding

    # Preprocess frames
    processed_frames = torch.stack([preprocess(frame) for frame in frames])
    device = next(clip_model.parameters()).device
    processed_frames = processed_frames.to(device)

    # Get embeddings
    with torch.no_grad():
        embeddings = clip_model.encode_image(processed_frames)
        # Average across all frames
        avg_embedding = embeddings.mean(dim=0)

    return avg_embedding

def retrieve_relevant_segments(query: str, segments: List[VideoSegment], clip_model, preprocess, k: int = 3):
    """Retrieve most relevant video segments using CLIP-based similarity"""
    if not segments:
        return []

    # 部分 CLIP 封装没有 .device，从参数取设备
    device = next(clip_model.parameters()).device
    # Encode the query
    with torch.no_grad():
        text_tokens = clip.tokenize([query]).to(device)
        query_embedding = clip_model.encode_text(text_tokens).squeeze(0)

    # Compute similarities with each segment
    similarities = []
    for segment in segments:
        segment_embedding = embed_frames(segment.frames, clip_model, preprocess)
        similarity = torch.cosine_similarity(query_embedding.unsqueeze(0),
                                          segment_embedding.unsqueeze(0)).item()
        similarities.append((similarity, segment))

    # Sort by similarity and return top-k
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [seg for _, seg in similarities[:k]]


def pil_frames_to_base64(frames: List[Image.Image], quality: int = 85) -> List[str]:
    """将 PIL 帧列表转为 base64 JPEG 字符串列表."""
    out = []
    for img in frames:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


def query_vllm_with_frames(
    client: OpenAI,
    model: str,
    frames_pil: List[Image.Image],
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    max_frames: int = 32,
):
    """用 base64 帧序列调用 vLLM Chat API. 若帧数超过 max_frames 则均匀采样."""
    if len(frames_pil) > max_frames:
        step = len(frames_pil) / max_frames
        indices = [int(i * step) for i in range(max_frames)]
        frames_pil = [frames_pil[i] for i in indices]
    b64_list = pil_frames_to_base64(frames_pil)
    content = []
    for b64 in b64_list:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help=".../LongVideoBench")
    ap.add_argument("--out", required=True, help="outputs/predictions.json")
    ap.add_argument("--api_base", default="http://localhost:8000/v1", help="vLLM API base URL")
    ap.add_argument("--model", default="qwen3-vl", help="vLLM served model name")
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--num_frames", type=int, default=32, help="最多传入 vLLM 的帧数 (检索后的帧会做均匀采样)")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top_k_segments", type=int, default=3, help="Top-k segments to retrieve per query")
    args = ap.parse_args()

    # 相对路径 data_root 解析到项目根下 (便于在 script/ 下运行)
    data_root = args.data_root
    if not os.path.isabs(data_root) and not os.path.isdir(data_root):
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _project_root = os.path.dirname(_script_dir)
        _candidate = os.path.join(_project_root, data_root)
        if os.path.isdir(_candidate):
            args.data_root = os.path.abspath(_candidate)
            print(f"[INFO] data_root 解析为: {args.data_root}")
    elif not os.path.isabs(data_root):
        args.data_root = os.path.abspath(data_root)

    val_path = os.path.join(args.data_root, "lvb_val.json")
    samples = load_json(val_path)
    if args.limit and args.limit > 0:
        samples = samples[:args.limit]

    # vLLM 客户端
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)
    print(f"[INFO] 连接 vLLM: {args.api_base}")
    try:
        models = client.models.list()
        print(f"[INFO] 可用模型: {[m.id for m in models.data]}")
    except Exception as e:
        print(f"[ERROR] 无法连接 vLLM: {e}")
        return

    # Initialize CLIP model for retrieval
    print("Loading CLIP model for RAG...")
    clip_model, preprocess = clip.load("ViT-B/32", device="cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    results = []
    for idx, ex in enumerate(samples):
            try:
                # Get video path
                video_rel = ex.get("video", ex.get("video_path", ex.get("video_name")))
                if video_rel is None:
                    raise KeyError("No video field in sample.")
                video_path = video_rel if os.path.isabs(video_rel) else os.path.join(args.data_root, "videos", video_rel)

                # Look for video in alternative locations
                if not os.path.exists(video_path):
                    base = os.path.basename(video_rel)
                    found = None
                    for root, _, files in os.walk(os.path.join(args.data_root, "videos")):
                        if base in files:
                            found = os.path.join(root, base)
                            break
                    if found is None:
                        print(f"Warning: Video not found: {video_path}, skipping...")
                        continue
                    video_path = found

                question = ex.get("question", ex.get("query", ex.get("prompt")))
                if question is None:
                    raise KeyError("No question field in sample.")

                options = ex.get("options", ex.get("choices", ex.get("candidates")))
                if options is None or not isinstance(options, list):
                    raise KeyError("No options/choices list in sample.")

                # LongVideoBench 标注用 correct_choice (0 起始整数)，无 answer/label
                gt = ex.get("answer", ex.get("label", ex.get("correct_choice", None)))
                gt_letter = None
                if isinstance(gt, str):
                    gt_letter = parse_letter(gt, len(options)) or None
                    if gt_letter is None:
                        for i, opt in enumerate(options):
                            if gt.strip() == str(opt).strip():
                                gt_letter = CHOICE_LETTERS[i]
                                break
                elif isinstance(gt, int) and 0 <= gt < len(options):
                    gt_letter = CHOICE_LETTERS[gt]

                # RAG: Extract and retrieve relevant segments
                print(f"Processing sample {idx+1}/{len(samples)}: {ex.get('id', 'N/A')}")

                try:
                    # Extract video segments
                    segments = extract_video_segments(video_path, num_segments=8, frames_per_segment=8)

                    # Retrieve top-k relevant segments based on question
                    retrieved_segments = retrieve_relevant_segments(
                        question, segments, clip_model, preprocess, k=args.top_k_segments
                    )

                    # Combine frames from retrieved segments
                    all_retrieved_frames = []
                    for seg in retrieved_segments:
                        all_retrieved_frames.extend(seg.frames)

                    # Limit total frames to avoid exceeding context
                    if len(all_retrieved_frames) > args.num_frames:
                        step = len(all_retrieved_frames) // args.num_frames
                        all_retrieved_frames = all_retrieved_frames[::step][:args.num_frames]

                except Exception as e:
                    print(f"Error in RAG processing: {e}, using fallback...")
                    all_retrieved_frames = []
                    retrieved_segments = []

                prompt = build_prompt(question, options)

                # 无检索帧时跳过该样本或使用空帧会报错，这里用单帧占位
                if not all_retrieved_frames:
                    try:
                        import cv2
                        cap = cv2.VideoCapture(video_path)
                        ret, frame = cap.read()
                        cap.release()
                        if ret:
                            all_retrieved_frames = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))]
                    except Exception:
                        pass
                if not all_retrieved_frames:
                    results.append({"error": "No frames for RAG", "raw": ex})
                    continue

                out_text = query_vllm_with_frames(
                    client=client,
                    model=args.model,
                    frames_pil=all_retrieved_frames,
                    prompt=prompt,
                    max_tokens=args.max_new_tokens,
                    temperature=0.0,
                    max_frames=args.num_frames,
                )
                pred_letter = parse_letter(out_text, len(options))

                rec = {
                    "qid": ex.get("qid", ex.get("id", None)),
                    "video": os.path.relpath(video_path, args.data_root),
                    "pred": pred_letter,
                    "pred_text": out_text,
                    "gt": gt_letter,
                    "num_options": len(options),
                    "retrieved_segments": len(retrieved_segments),
                }
                results.append(rec)

            except Exception as e:
                results.append({"error": str(e), "raw": ex})

    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump(results, wf, ensure_ascii=False, indent=2)
    print(f"Done. Wrote predictions to: {args.out}")

if __name__ == "__main__":
    main()