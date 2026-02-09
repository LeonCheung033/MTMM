#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CG-Bench 评测脚本 - RAG 方案，通过 vLLM OpenAI-compatible API 调用 Qwen3-VL
视频经 CLIP 检索得到相关片段后，将片段帧以 base64 传入 vLLM 进行问答。

前置条件:
  1. 先启动 vLLM 服务: bash script/serve_qwen3vl_vllm.sh
  2. pip install openai clip torch Pillow opencv-python decord
"""

import os
import re
import json
import argparse
import base64
import io
import numpy as np
import tempfile
import shutil
import zipfile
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


def load_cgbench(data_root: str, json_file: str = "cgbench.json"):
    """加载 CG-Bench 数据集."""
    json_path = os.path.join(data_root, json_file)
    if not os.path.exists(json_path):
        candidates = ["cgbench.json", "cgbench_mini.json"]
        for cand in candidates:
            cand_path = os.path.join(data_root, cand)
            if os.path.exists(cand_path):
                json_path = cand_path
                break
        else:
            raise FileNotFoundError(f"在 {data_root} 下找不到 CG-Bench JSON 文件")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "data" in data:
        data = data["data"]

    return data


def find_video_file(data_root: str, video_uid: str, qid: int = None, extract_dir: str = None) -> Optional[str]:
    """查找视频文件，支持从压缩包中提取."""
    # 方式1: 直接匹配 video_uid.mp4
    video_path = os.path.join(data_root, f"{video_uid}.mp4")
    if os.path.exists(video_path):
        return video_path

    # 方式2: 如果提供了 qid，尝试 qid.mp4
    if qid is not None:
        video_path = os.path.join(data_root, f"{qid}.mp4")
        if os.path.exists(video_path):
            return video_path

    # 方式3: 遍历目录查找完全匹配 video_uid 的文件
    for root, _, files in os.walk(data_root):
        if '.zip' in root or 'temp' in root.lower():
            continue
        for file in files:
            if file.endswith(".mp4"):
                base_name = file.replace(".mp4", "")
                if base_name == video_uid:
                    return os.path.join(root, file)
                if qid is not None and base_name == str(qid):
                    return os.path.join(root, file)

    # 方式4: 在压缩包中查找
    zip_files = sorted([f for f in os.listdir(data_root) if f.endswith('.zip')])
    for zip_file in zip_files:
        zip_path = os.path.join(data_root, zip_file)
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                target_file = f"{video_uid}.mp4"
                if target_file in z.namelist():
                    if extract_dir is None:
                        extract_dir = tempfile.mkdtemp(prefix='cgbench_video_')
                    else:
                        os.makedirs(extract_dir, exist_ok=True)
                    
                    extracted_path = os.path.join(extract_dir, target_file)
                    os.makedirs(os.path.dirname(extracted_path) or extract_dir, exist_ok=True)
                    z.extract(target_file, extract_dir)
                    
                    if os.path.exists(extracted_path):
                        return extracted_path
        except Exception as e:
            continue

    return None


def build_prompt(question: str, options: List[str]) -> str:
    """构建提示词."""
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
    """从文本中解析选项字母."""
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


def extract_video_segments(video_path: str, num_segments: int = 5, frames_per_segment: int = 16):
    """提取视频关键片段用于 RAG."""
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
        return [VideoSegment(0, 1, [])]
    except Exception as e:
        print(f"Error extracting segments: {e}")
        return [VideoSegment(0, 1, [])]


def embed_frames(frames: List[Image.Image], clip_model, preprocess) -> torch.Tensor:
    """使用 CLIP 创建帧的嵌入."""
    if not frames:
        return torch.zeros(512)

    processed_frames = torch.stack([preprocess(frame) for frame in frames])
    device = next(clip_model.parameters()).device
    processed_frames = processed_frames.to(device)

    with torch.no_grad():
        embeddings = clip_model.encode_image(processed_frames)
        avg_embedding = embeddings.mean(dim=0)

    return avg_embedding


def retrieve_relevant_segments(query: str, segments: List[VideoSegment], clip_model, preprocess, k: int = 3):
    """使用 CLIP 检索最相关的视频片段."""
    if not segments:
        return []

    device = next(clip_model.parameters()).device
    with torch.no_grad():
        text_tokens = clip.tokenize([query]).to(device)
        query_embedding = clip_model.encode_text(text_tokens).squeeze(0)

    similarities = []
    for segment in segments:
        segment_embedding = embed_frames(segment.frames, clip_model, preprocess)
        similarity = torch.cosine_similarity(query_embedding.unsqueeze(0),
                                          segment_embedding.unsqueeze(0)).item()
        similarities.append((similarity, segment))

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
    """用 base64 帧序列调用 vLLM Chat API."""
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
    parser = argparse.ArgumentParser(description="CG-Bench 评测 - RAG 方案")
    parser.add_argument("--data_root", type=str, required=True,
                        help="CG-Bench 数据集根目录")
    parser.add_argument("--json_file", type=str, default="cgbench.json",
                        help="JSON 标注文件名")
    parser.add_argument("--out", type=str, required=True,
                        help="输出 JSON 文件路径")
    parser.add_argument("--limit", type=int, default=None,
                        help="限制样本数")
    parser.add_argument("--start_index", type=int, default=0,
                        help="从指定索引开始处理")
    parser.add_argument("--skip_missing", action="store_true",
                        help="自动跳过找不到视频文件的样本")

    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1",
                        help="vLLM API base URL")
    parser.add_argument("--model", type=str, default="qwen3-vl",
                        help="served-model-name")
    parser.add_argument("--api_key", type=str, default="EMPTY")

    parser.add_argument("--num_frames", type=int, default=32,
                        help="最多传入 vLLM 的帧数")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--top_k_segments", type=int, default=3,
                        help="每个查询检索的 top-k 片段数")
    parser.add_argument("--num_segments", type=int, default=5,
                        help="视频分割的片段数")

    args = parser.parse_args()

    # 解析相对路径
    data_root = args.data_root
    if not os.path.isabs(data_root) and not os.path.isdir(data_root):
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _project_root = os.path.dirname(_script_dir)
        _candidate = os.path.join(_project_root, data_root)
        if os.path.isdir(_candidate):
            args.data_root = os.path.abspath(_candidate)
            print(f"[INFO] data_root 解析为项目根下路径: {args.data_root}")
    elif not os.path.isabs(data_root):
        args.data_root = os.path.abspath(data_root)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # 初始化 vLLM 客户端
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)
    print(f"[INFO] 连接 vLLM: {args.api_base}")
    try:
        models = client.models.list()
        print(f"[INFO] 可用模型: {[m.id for m in models.data]}")
    except Exception as e:
        print(f"[ERROR] 无法连接 vLLM: {e}")
        return

    # 初始化 CLIP 模型用于检索
    print("Loading CLIP model for RAG...")
    clip_model, preprocess = clip.load("ViT-B/32", device="cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据集
    print(f"[INFO] 加载数据集: {args.data_root}")
    dataset = load_cgbench(args.data_root, args.json_file)
    print(f"[INFO] 数据集大小: {len(dataset)}")

    if args.start_index > 0:
        dataset = dataset[args.start_index:]
        print(f"[INFO] 从索引 {args.start_index} 开始处理")
    
    if args.limit:
        dataset = dataset[: args.limit]
        print(f"[INFO] 限制为: {args.limit} 条")

    # 创建共享的临时解压目录
    temp_extract_dir = tempfile.mkdtemp(prefix='cgbench_videos_')
    results = []
    skipped = 0

    try:
        for idx, item in enumerate(dataset):
            qid = item.get("qid", "unknown")
            video_uid = item.get("video_uid", "")
            
            print(f"[{idx+1}/{len(dataset)}] qid={qid} video_uid={video_uid}")

            if not video_uid:
                results.append({
                    "qid": qid,
                    "error": "video_uid 字段缺失",
                    "error_type": "data_error",
                    "prediction": "",
                })
                continue

            # 查找视频文件
            video_path = find_video_file(args.data_root, video_uid, qid=qid, extract_dir=temp_extract_dir)
            if not video_path:
                error_msg = f"视频文件不存在: 尝试了 {video_uid}.mp4 和 {qid}.mp4"
                if args.skip_missing:
                    skipped += 1
                    print(f"  -> SKIPPED: {error_msg}")
                    continue
                results.append({
                    "qid": qid,
                    "video_uid": video_uid,
                    "error": error_msg,
                    "error_type": "file_not_found",
                    "prediction": "",
                })
                continue

            question = item.get("question", "")
            choices = item.get("choices", [])
            right_answer = item.get("right_answer", "")

            if not question:
                results.append({
                    "qid": qid,
                    "error": "question 字段缺失",
                    "error_type": "data_error",
                    "prediction": "",
                })
                continue

            try:
                # 提取视频片段
                segments = extract_video_segments(video_path, num_segments=args.num_segments)
                
                # 检索相关片段
                retrieved_segments = retrieve_relevant_segments(
                    question, segments, clip_model, preprocess, k=args.top_k_segments
                )
                
                if not retrieved_segments:
                    # 如果没有检索到片段，使用所有片段
                    retrieved_segments = segments[:args.top_k_segments]

                # 合并检索到的片段的所有帧
                all_frames = []
                for seg in retrieved_segments:
                    all_frames.extend(seg.frames)

                if not all_frames:
                    # 如果还是没有帧，使用第一个片段
                    if segments:
                        all_frames = segments[0].frames

                # 构建 prompt
                prompt = build_prompt(question, choices)

                # 调用 vLLM
                prediction_text = query_vllm_with_frames(
                    client=client,
                    model=args.model,
                    frames_pil=all_frames,
                    prompt=prompt,
                    max_tokens=args.max_new_tokens,
                    max_frames=args.num_frames,
                )

                pred_letter = parse_letter(prediction_text, len(choices)) if choices else None

            except Exception as e:
                error_msg = str(e) if str(e) else f"{type(e).__name__}: {repr(e)}"
                results.append({
                    "qid": qid,
                    "video_uid": video_uid,
                    "error": error_msg,
                    "error_type": "inference_error",
                    "prediction": "",
                })
                print(f"  -> ERROR: {error_msg}")
                continue

            result = {
                "qid": qid,
                "video_uid": video_uid,
                "question": question,
                "prediction": pred_letter,
                "prediction_text": prediction_text,
                "right_answer": right_answer,
                "choices": choices,
                "retrieved_segments": len(retrieved_segments),
            }

            # CG-Bench 特有字段
            if "answer" in item:
                result["answer"] = item["answer"]
            if "clue_intervals" in item:
                result["clue_intervals"] = item["clue_intervals"]
            if "domain" in item:
                result["domain"] = item["domain"]
            if "sub_category" in item:
                result["sub_category"] = item["sub_category"]
            if "duration" in item:
                result["duration"] = item["duration"]

            results.append(result)
            print(f"  -> pred={pred_letter} gt={right_answer} retrieved={len(retrieved_segments)}")

    finally:
        # 清理临时目录
        if os.path.exists(temp_extract_dir):
            try:
                shutil.rmtree(temp_extract_dir)
            except:
                pass

    # 写结果
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 统计
    total = len(results)
    errors = sum(1 for r in results if "error" in r)
    file_not_found = sum(1 for r in results if r.get("error_type") == "file_not_found")
    inference_errors = sum(1 for r in results if r.get("error_type") == "inference_error")
    correct, evaluated = 0, 0
    
    for r in results:
        if "right_answer" in r and r.get("prediction"):
            evaluated += 1
            p = r["prediction"].strip().upper()
            a = r["right_answer"].strip().upper()
            if p == a:
                correct += 1

    print(f"\n{'='*50}")
    print(f"评测完成!")
    print(f"  总数: {total}  |  成功: {total - errors}  |  错误: {errors}")
    if skipped > 0:
        print(f"    - 跳过的样本: {skipped}")
    if file_not_found > 0:
        print(f"    - 文件未找到: {file_not_found}")
    if inference_errors > 0:
        print(f"    - 推理错误: {inference_errors}")
    if evaluated:
        print(f"  准确率: {correct}/{evaluated} = {correct/evaluated*100:.1f}%")
    print(f"  输出: {args.out}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
