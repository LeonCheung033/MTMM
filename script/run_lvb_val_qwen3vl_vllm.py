"""
run_lvb_val_qwen3vl_vllm.py
============================================================
LongVideoBench 评测脚本 - vLLM OpenAI-compatible API 版本
============================================================

前置条件:
  1. 先启动 vLLM 服务:  bash serve_qwen3vl_vllm.sh
  2. pip install openai decord Pillow

使用方式:
python run_lvb_val_qwen3vl_vllm.py \
    --data_root LongVideoBench \
    --out outputs/test_vllm.json \
    --limit 1

主要改动 (相比原始 HF 本地推理脚本):
  - 移除 model/processor 本地加载 (不再占用 GPU 显存)
  - 通过 OpenAI-compatible API 调用 vLLM 服务
  - 视频统一用 base64 抽帧传入 (客户端 decord 抽帧后以 image_url 序列发送)
  - 支持多线程并发请求加速评测
"""

import argparse
import base64
import json
import os
import sys
import time
import io
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI


# ============================================================
# 视频处理工具函数
# ============================================================

def encode_video_to_base64_frames(video_path: str,
                                   max_frames: int = 32,
                                   target_fps: float = 1.0):
    """
    用 decord 从视频中按指定 fps 抽帧, 返回 base64 编码的 JPEG 帧列表.
    注意: 长视频（如 190s 约 5700 帧）只采 32 帧时，均匀采样约每 6 秒一帧，
    很大概率错过题目对应的关键片段；可适当增大 max_frames（受 vLLM max_model_len 限制）。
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


# ============================================================
# 数据集加载
# ============================================================

def load_longvideobench(data_root: str, split: str = "val"):
    """
    加载 LongVideoBench 数据集.
    自动搜索标注 JSON 文件.
    """
    import glob

    possible_names = [
        f"lvb_{split}.json",
        f"{split}.json",
        f"LongVideoBench_{split}.json",
        "data.json",
    ]

    anno_file = None
    for name in possible_names:
        candidate = os.path.join(data_root, name)
        if os.path.exists(candidate):
            anno_file = candidate
            break

    if anno_file is None:
        json_files = glob.glob(
            os.path.join(data_root, "**", "*.json"), recursive=True
        )
        if json_files:
            anno_file = json_files[0]
            print(f"[INFO] 自动发现标注文件: {anno_file}")
        else:
            raise FileNotFoundError(
                f"在 {data_root} 下找不到标注文件, 尝试过: {possible_names}"
            )

    with open(anno_file, "r") as f:
        data = json.load(f)

    if isinstance(data, dict) and "data" in data:
        data = data["data"]

    return data


# ============================================================
# 处理单个样本
# ============================================================

def process_single_item(client, model, item, data_root, max_frames, target_fps):
    """处理单个评测样本, 返回结果 dict (视频统一 base64 抽帧传入)."""

    # 解析视频路径
    video_file = item.get("video", item.get("video_path", ""))
    if not os.path.isabs(video_file):
        video_path = os.path.join(data_root, video_file)
    else:
        video_path = video_file

    # 视频不存在时尝试 videos/ 子目录
    if not os.path.exists(video_path):
        alt = os.path.join(data_root, "videos", os.path.basename(video_file))
        if os.path.exists(alt):
            video_path = alt
        else:
            return {
                "id": item.get("id", "unknown"),
                "error": f"视频文件不存在: {video_path}",
                "prediction": "",
            }

    question = item.get("question", item.get("prompt", ""))
    options = item.get("options", item.get("candidates", None))

    try:
        prediction = query_vllm_with_video(
            client=client,
            model=model,
            video_path=video_path,
            question=question,
            options=options,
            max_frames=max_frames,
            target_fps=target_fps,
        )
    except Exception as e:
        return {
            "id": item.get("id", "unknown"),
            "error": str(e),
            "prediction": "",
        }

    result = {
        "id": item.get("id", "unknown"),
        "question": question,
        "prediction": prediction,
    }

    if "answer" in item:
        result["answer"] = item["answer"]
    if "correct_choice" in item:
        result["correct_choice"] = item["correct_choice"]

    return result


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="LongVideoBench 评测 - vLLM API 版本"
    )
    # 数据相关
    parser.add_argument("--data_root", type=str, required=True,
                        help="LongVideoBench 数据集根目录")
    parser.add_argument("--out", type=str, required=True,
                        help="输出 JSONL 文件路径")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--limit", type=int, default=None,
                        help="限制样本数 (调试用)")

    # vLLM API 配置
    parser.add_argument("--api_base", type=str,
                        default="http://localhost:8000/v1",
                        help="vLLM API base URL")
    parser.add_argument("--model", type=str, default="qwen3-vl",
                        help="served-model-name")
    parser.add_argument("--api_key", type=str, default="EMPTY")

    # 视频处理 (统一 base64 抽帧传入)
    parser.add_argument("--max_frames", type=int, default=32,
                        help="最多传多少帧。长视频只采 32 帧易漏关键片段，可酌情增大(如 64/128)，需满足 帧数×约1k tokens+文本 < vLLM max_model_len")
    parser.add_argument("--target_fps", type=float, default=1.0)

    # 并发
    parser.add_argument("--concurrency", type=int, default=1,
                        help="并发线程数")

    args = parser.parse_args()

    # 相对路径的 data_root：若当前目录下不存在，则按项目根目录解析（便于在 script/ 下运行）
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
    dataset = load_longvideobench(args.data_root, args.split)
    print(f"[INFO] 数据集大小: {len(dataset)}")

    if args.limit:
        dataset = dataset[: args.limit]
        print(f"[INFO] 限制为: {args.limit} 条")

    # ---- 3. 评测 ----
    results = []
    t0 = time.time()

    if args.concurrency <= 1:
        for i, item in enumerate(dataset):
            print(f"[{i+1}/{len(dataset)}] id={item.get('id', i)}")
            r = process_single_item(
                client, args.model, item, args.data_root,
                args.max_frames, args.target_fps,
            )
            results.append(r)
            print(f"  -> {r.get('prediction', '')[:100]}")
            if "error" in r:
                print(f"  -> ERROR: {r['error']}")
    else:
        print(f"[INFO] 并发线程数: {args.concurrency}")
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {
                pool.submit(
                    process_single_item,
                    client, args.model, item, args.data_root,
                    args.max_frames, args.target_fps,
                ): i
                for i, item in enumerate(dataset)
            }
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(
                    f"[{len(results)}/{len(dataset)}] "
                    f"id={r.get('id','?')} "
                    f"pred={r.get('prediction','')[:80]}"
                )

    elapsed = time.time() - t0

    # ---- 4. 写结果 (JSON 数组) ----
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- 5. 统计 ----
    total = len(results)
    errors = sum(1 for r in results if "error" in r)
    correct, evaluated = 0, 0
    for r in results:
        if "answer" in r and r.get("prediction"):
            evaluated += 1
            p = r["prediction"].strip().upper()
            a = str(r["answer"]).strip().upper()
            if p == a or p.startswith(a) or a.startswith(p):
                correct += 1

    print(f"\n{'='*50}")
    print(f"评测完成!")
    print(f"  总数: {total}  |  错误: {errors}  |  耗时: {elapsed:.1f}s")
    if evaluated:
        print(f"  准确率: {correct}/{evaluated} = {correct/evaluated*100:.1f}%")
    print(f"  输出: {args.out}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
