#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CG-Bench 评测脚本 - vLLM OpenAI-compatible API 版本
============================================================

前置条件:
  1. 先启动 vLLM 服务: bash serve_qwen3vl_vllm.sh
  2. pip install openai decord Pillow

使用方式:
python run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_vllm.json \
    --limit 1

主要特点:
  - 通过 OpenAI-compatible API 调用 vLLM 服务
  - 视频统一用 base64 抽帧传入 (客户端 decord 抽帧后以 image_url 序列发送)
  - 支持多线程并发请求加速评测
  - 适配 CG-Bench 数据格式 (video_uid, choices, right_answer)
"""

import argparse
import base64
import json
import os
import sys
import time
import io
import re
import glob
import zipfile
import tempfile
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from openai import OpenAI

CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ============================================================
# 视频处理工具函数
# ============================================================

def encode_video_to_base64_frames(video_path: str,
                                   max_frames: int = 32,
                                   target_fps: float = 1.0):
    """
    用 decord 从视频中按指定 fps 抽帧, 返回 base64 编码的 JPEG 帧列表.
    """
    from decord import VideoReader, cpu
    from PIL import Image

    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()

    # 按目标 fps 抽帧
    frame_interval = max(1, int(video_fps / target_fps))
    frame_indices = list(range(0, total_frames, frame_interval))

    # 如果超过最大帧数, 均匀采样
    if len(frame_indices) > max_frames:
        step = len(frame_indices) / max_frames
        frame_indices = [frame_indices[int(i * step)] for i in range(max_frames)]

    frames = vr.get_batch(frame_indices).asnumpy()

    base64_frames = []
    for frame in frames:
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        base64_frames.append(b64)

    return base64_frames, video_fps


# ============================================================
# 调用 vLLM API 进行视频问答
# ============================================================

def query_vllm_with_video(
    client: OpenAI,
    model: str,
    video_path: str,
    question: str,
    options: list = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    max_frames: int = 32,
    target_fps: float = 1.0,
):
    """
    调用 vLLM OpenAI-compatible Chat API 进行视频问答.
    视频统一用 base64 抽帧传入 (客户端 decord 抽帧后以 image_url 序列发送).
    """
    # 构造 prompt (多选题格式)
    if options:
        option_text = "\n".join(
            [f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)]
        )
        prompt = (
            f"{question}\n\n{option_text}\n\n"
            f"Please answer with the correct option letter only."
        )
    else:
        prompt = question

    # 构造 multimodal content：base64 帧序列
    frames_b64, _ = encode_video_to_base64_frames(
        video_path, max_frames=max_frames, target_fps=target_fps
    )
    content = []
    for b64 in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    return response.choices[0].message.content.strip()


def parse_letter(text: str, n: int) -> Optional[str]:
    """从文本中解析选项字母 (A-Z)."""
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


# ============================================================
# 数据集加载
# ============================================================

def load_cgbench(data_root: str, json_file: str = "cgbench.json"):
    """
    加载 CG-Bench 数据集.
    支持 cgbench.json 或 cgbench_mini.json
    """
    json_path = os.path.join(data_root, json_file)
    if not os.path.exists(json_path):
        # 尝试其他可能的文件名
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


# ============================================================
# 处理单个样本
# ============================================================

def find_video_file(data_root: str, video_uid: str, qid: int = None, extract_dir: str = None) -> Optional[str]:
    """
    根据 video_uid 和 qid 查找视频文件.
    CG-Bench 视频文件可能的命名方式:
    1. {video_uid}.mp4 (如 BV1s94y1G7RD.mp4) - 已解压的文件
    2. {qid}.mp4 (如 26.mp4) - 已解压的文件
    3. 在压缩包中查找 {video_uid}.mp4，如果找到则临时解压
    
    参数:
        data_root: 数据集根目录
        video_uid: 视频UID
        qid: 问题ID（可选）
        extract_dir: 临时解压目录（如果为None，会创建临时目录）
    
    返回:
        视频文件路径，如果找不到返回None
    """
    # 方式1: 直接匹配 video_uid.mp4（已解压的文件）
    video_path = os.path.join(data_root, f"{video_uid}.mp4")
    if os.path.exists(video_path):
        return video_path

    # 方式2: 如果提供了 qid，尝试 qid.mp4（已解压的文件）
    if qid is not None:
        video_path = os.path.join(data_root, f"{qid}.mp4")
        if os.path.exists(video_path):
            return video_path

    # 方式3: 遍历目录查找完全匹配 video_uid 的文件（已解压的文件）
    for root, _, files in os.walk(data_root):
        # 跳过压缩包和临时目录
        if '.zip' in root or 'temp' in root.lower():
            continue
        for file in files:
            if file.endswith(".mp4"):
                base_name = file.replace(".mp4", "")
                # 完全匹配 video_uid
                if base_name == video_uid:
                    return os.path.join(root, file)
                # 如果提供了 qid，也尝试匹配 qid
                if qid is not None and base_name == str(qid):
                    return os.path.join(root, file)

    # 方式4: 在压缩包中查找
    zip_files = sorted([f for f in os.listdir(data_root) if f.endswith('.zip')])
    for zip_file in zip_files:
        zip_path = os.path.join(data_root, zip_file)
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                # 查找匹配的视频文件
                target_file = f"{video_uid}.mp4"
                if target_file in z.namelist():
                    # 找到文件，需要解压
                    if extract_dir is None:
                        extract_dir = tempfile.mkdtemp(prefix='cgbench_video_')
                    else:
                        os.makedirs(extract_dir, exist_ok=True)
                    
                    # 解压文件（只解压目标文件）
                    extracted_path = os.path.join(extract_dir, target_file)
                    # 确保目录存在
                    os.makedirs(os.path.dirname(extracted_path) or extract_dir, exist_ok=True)
                    z.extract(target_file, extract_dir)
                    
                    if os.path.exists(extracted_path):
                        return extracted_path
        except Exception as e:
            # 跳过无法读取的压缩包
            continue

    # 方式5: 如果都找不到，返回 None
    return None


def process_single_item(client, model, item, data_root, max_frames, target_fps, temp_extract_dir=None):
    """处理单个评测样本, 返回结果 dict (视频统一 base64 抽帧传入)."""

    qid = item.get("qid", "unknown")
    video_uid = item.get("video_uid", "")
    
    if not video_uid:
        return {
            "qid": qid,
            "error": "video_uid 字段缺失",
            "prediction": "",
        }

    # 查找视频文件（包括从压缩包中提取）
    # 如果 temp_extract_dir 为 None，find_video_file 会创建临时目录
    video_path = find_video_file(data_root, video_uid, qid=qid, extract_dir=temp_extract_dir)
    if not video_path:
        # 尝试列出可能的候选文件（用于调试）
        all_mp4 = []
        for root, _, files in os.walk(data_root):
            for f in files:
                if f.endswith(".mp4"):
                    all_mp4.append(os.path.relpath(os.path.join(root, f), data_root))
        
        # 检查是否有部分匹配的文件（用于提示）
        partial_matches = [f for f in all_mp4 if video_uid[:8] in f or str(qid) in f.replace(".mp4", "")]
        
        error_msg = f"视频文件不存在: 尝试了 {video_uid}.mp4 和 {qid}.mp4"
        if partial_matches:
            error_msg += f" (找到 {len(partial_matches)} 个部分匹配的文件，但未完全匹配)"
        
        return {
            "qid": qid,
            "video_uid": video_uid,
            "error": error_msg,
            "error_type": "file_not_found",
            "prediction": "",
        }

    question = item.get("question", "")
    choices = item.get("choices", [])
    right_answer = item.get("right_answer", "")  # CG-Bench 用 right_answer (如 "C")

    if not question:
        return {
            "qid": qid,
            "error": "question 字段缺失",
            "prediction": "",
        }

    try:
        prediction_text = query_vllm_with_video(
            client=client,
            model=model,
            video_path=video_path,
            question=question,
            options=choices,
            max_frames=max_frames,
            target_fps=target_fps,
        )
        pred_letter = parse_letter(prediction_text, len(choices)) if choices else None
    except Exception as e:
        error_msg = str(e) if str(e) else f"{type(e).__name__}: {repr(e)}"
        return {
            "qid": qid,
            "video_uid": video_uid,
            "error": error_msg,
            "error_type": "inference_error",
            "prediction": "",
        }

    result = {
        "qid": qid,
        "video_uid": video_uid,
        "question": question,
        "prediction": pred_letter,
        "prediction_text": prediction_text,
        "right_answer": right_answer,
        "choices": choices,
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

    return result


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="CG-Bench 评测 - vLLM API 版本"
    )
    # 数据相关
    parser.add_argument("--data_root", type=str, required=True,
                        help="CG-Bench 数据集根目录 (包含 cgbench.json 和视频文件)")
    parser.add_argument("--json_file", type=str, default="cgbench.json",
                        help="JSON 标注文件名 (cgbench.json 或 cgbench_mini.json)")
    parser.add_argument("--out", type=str, required=True,
                        help="输出 JSON 文件路径 (单个 JSON 数组)")
    parser.add_argument("--limit", type=int, default=None,
                        help="限制样本数 (调试用)")
    parser.add_argument("--skip_missing", action="store_true",
                        help="自动跳过找不到视频文件的样本，继续处理下一个")
    parser.add_argument("--start_index", type=int, default=0,
                        help="从指定索引开始处理 (用于跳过前面的样本)")

    # vLLM API 配置
    parser.add_argument("--api_base", type=str,
                        default="http://localhost:8000/v1",
                        help="vLLM API base URL")
    parser.add_argument("--model", type=str, default="qwen3-vl",
                        help="served-model-name")
    parser.add_argument("--api_key", type=str, default="EMPTY")

    # 视频处理 (统一 base64 抽帧传入)
    parser.add_argument("--max_frames", type=int, default=32,
                        help="最多传多少帧 (需满足 帧数×每帧约 1k tokens + 文本 < vLLM max_model_len, 默认 32)")
    parser.add_argument("--target_fps", type=float, default=1.0)

    # 并发
    parser.add_argument("--concurrency", type=int, default=1,
                        help="并发线程数")

    args = parser.parse_args()

    # 相对路径的 data_root：若当前目录下不存在，则按项目根目录解析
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

    # ---- 1. 初始化 OpenAI 客户端 ----
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)

    print(f"[INFO] 连接 vLLM 服务: {args.api_base}")
    try:
        models = client.models.list()
        print(f"[INFO] 可用模型: {[m.id for m in models.data]}")
    except Exception as e:
        print(f"[ERROR] 无法连接 vLLM 服务: {e}")
        print("[ERROR] 请先启动: bash serve_qwen3vl_vllm.sh")
        sys.exit(1)

    # ---- 2. 加载数据集 ----
    print(f"[INFO] 加载数据集: {args.data_root}")
    dataset = load_cgbench(args.data_root, args.json_file)
    print(f"[INFO] 数据集大小: {len(dataset)}")

    if args.start_index > 0:
        dataset = dataset[args.start_index:]
        print(f"[INFO] 从索引 {args.start_index} 开始处理")
    
    if args.limit:
        dataset = dataset[: args.limit]
        print(f"[INFO] 限制为: {args.limit} 条")

    # ---- 3. 评测 ----
    results = []
    t0 = time.time()
    
    # 创建共享的临时解压目录（用于从压缩包中提取视频）
    temp_extract_dir = tempfile.mkdtemp(prefix='cgbench_videos_')
    try:
        if args.concurrency <= 1:
            processed = 0
            skipped = 0
            for i, item in enumerate(dataset):
                qid = item.get("qid", i)
                video_uid = item.get("video_uid", "?")
                print(f"[{i+1}/{len(dataset)}] qid={qid} video_uid={video_uid}")
                r = process_single_item(
                    client, args.model, item, args.data_root,
                    args.max_frames, args.target_fps, temp_extract_dir=temp_extract_dir,
                )
                
                # 如果启用了 skip_missing 且是文件未找到错误，跳过该样本
                if args.skip_missing and r.get("error_type") == "file_not_found":
                    skipped += 1
                    print(f"  -> SKIPPED: {r['error']}")
                    continue
                
                results.append(r)
                processed += 1
                print(f"  -> pred={r.get('prediction', '')} gt={r.get('right_answer', '')}")
                if "error" in r:
                    print(f"  -> ERROR: {r['error']}")
            
            if skipped > 0:
                print(f"[INFO] 跳过了 {skipped} 个找不到文件的样本")
        else:
            print(f"[INFO] 并发线程数: {args.concurrency}")
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = {
                    pool.submit(
                        process_single_item,
                        client, args.model, item, args.data_root,
                        args.max_frames, args.target_fps, temp_extract_dir=temp_extract_dir,
                    ): i
                    for i, item in enumerate(dataset)
                }
                for fut in as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    print(
                        f"[{len(results)}/{len(dataset)}] "
                        f"qid={r.get('qid','?')} "
                        f"pred={r.get('prediction','')} "
                        f"gt={r.get('right_answer','')}"
                    )
    finally:
        # 清理临时目录（在 finally 中确保总是清理）
        if os.path.exists(temp_extract_dir):
            try:
                shutil.rmtree(temp_extract_dir)
            except:
                pass

    elapsed = time.time() - t0

    # ---- 4. 写结果 (JSON 数组格式) ----
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- 5. 统计 ----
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
    if file_not_found > 0:
        print(f"    - 文件未找到: {file_not_found}")
    if inference_errors > 0:
        print(f"    - 推理错误: {inference_errors}")
    print(f"  耗时: {elapsed:.1f}s")
    if evaluated:
        print(f"  准确率: {correct}/{evaluated} = {correct/evaluated*100:.1f}%")
    print(f"  输出: {args.out}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
