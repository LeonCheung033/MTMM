#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CG-Bench 评测脚本 - Memory 方案，通过 vLLM OpenAI-compatible API 调用 Qwen3-VL
先建 memory bank 并检索，再将视频以 base64 抽帧传入 vLLM 做问答。

前置条件:
  1. 先启动 vLLM 服务: bash script/serve_qwen3vl_vllm.sh
  2. pip install openai sentence-transformers faiss-cpu decord Pillow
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
from collections import deque
import heapq
from datetime import datetime
import faiss

from sentence_transformers import SentenceTransformer
from PIL import Image
from openai import OpenAI

CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class MemoryItem:
    id: str
    timestamp: float
    start_time: float
    end_time: float
    content: str
    embedding: np.ndarray
    relevance_score: float = 0.0
    creation_time: datetime = None

    def __post_init__(self):
        if self.creation_time is None:
            self.creation_time = datetime.now()


class AdvancedMemoryBank:
    """高级记忆库，使用 FAISS 进行快速检索."""
    def __init__(self, capacity: int = 200, compression_threshold: int = 100,
                 embedding_dim: int = 384, semantic_threshold: float = 0.1):
        self.capacity = capacity
        self.compression_threshold = compression_threshold
        self.semantic_threshold = semantic_threshold
        self.embedding_dim = embedding_dim

        self.memory_items: List[MemoryItem] = []
        self.access_counts: Dict[str, int] = {}
        self.recent_access: List[str] = deque(maxlen=50)

        # FAISS index for efficient similarity search
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.id_mapping = {}
        self.reverse_id_mapping = {}

        self.temporal_clusters = {}

    def add_memory(self, item: MemoryItem):
        """添加记忆项."""
        item.embedding = item.embedding / (np.linalg.norm(item.embedding) + 1e-8)

        is_duplicate = False
        for existing_idx, existing_item in enumerate(self.memory_items):
            if (existing_item.id.split('_')[0] == item.id.split('_')[0]):
                similarity = np.dot(existing_item.embedding, item.embedding)
                if similarity > (1.0 - self.semantic_threshold):
                    is_duplicate = True
                    existing_item.relevance_score = max(existing_item.relevance_score, item.relevance_score)
                    break

        if not is_duplicate:
            idx = len(self.memory_items)
            self.memory_items.append(item)
            self.access_counts[item.id] = self.access_counts.get(item.id, 0) + 1

            faiss_idx = self.index.ntotal
            self.index.add(np.array([item.embedding]))
            self.id_mapping[faiss_idx] = idx
            self.reverse_id_mapping[idx] = faiss_idx

            video_id = item.id.split('_')[0]
            if video_id not in self.temporal_clusters:
                self.temporal_clusters[video_id] = []
            self.temporal_clusters[video_id].append(idx)

            if len(self.memory_items) > self.capacity:
                self._compress_memory()

    def _compress_memory(self):
        """压缩记忆库."""
        if len(self.memory_items) <= self.compression_threshold:
            return

        access_scores = []
        for idx, item in enumerate(self.memory_items):
            access_score = self.access_counts.get(item.id, 0)
            access_scores.append((access_score, idx))

        access_scores.sort(key=lambda x: x[0])
        items_to_remove = access_scores[:len(self.memory_items) - self.compression_threshold]

        for _, idx in items_to_remove:
            if idx < len(self.memory_items):
                item = self.memory_items[idx]
                if idx in self.reverse_id_mapping:
                    faiss_idx = self.reverse_id_mapping[idx]
                    del self.id_mapping[faiss_idx]
                del self.reverse_id_mapping[idx]
                del self.access_counts[item.id]

        self.memory_items = [item for idx, item in enumerate(self.memory_items)
                            if idx not in [x[1] for x in items_to_remove]]

        self.index.reset()
        self.id_mapping = {}
        self.reverse_id_mapping = {}
        for idx, item in enumerate(self.memory_items):
            faiss_idx = self.index.ntotal
            self.index.add(np.array([item.embedding]))
            self.id_mapping[faiss_idx] = idx
            self.reverse_id_mapping[idx] = faiss_idx

    def retrieve(self, query_embedding: np.ndarray, k: int = 5) -> List[MemoryItem]:
        """检索最相关的记忆."""
        if self.index.ntotal == 0:
            return []

        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)

        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))

        retrieved_items = []
        for faiss_idx in indices[0]:
            if faiss_idx != -1:
                mem_idx = self.id_mapping[faiss_idx]
                item = self.memory_items[mem_idx]
                retrieved_items.append(item)
                self.access_counts[item.id] = self.access_counts.get(item.id, 0) + 1
                self.recent_access.append(item.id)

        return retrieved_items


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
    video_path = os.path.join(data_root, f"{video_uid}.mp4")
    if os.path.exists(video_path):
        return video_path

    if qid is not None:
        video_path = os.path.join(data_root, f"{qid}.mp4")
        if os.path.exists(video_path):
            return video_path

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


def build_prompt(question: str, options: List[str], retrieved_memories: List[str] = None) -> str:
    """构建提示词."""
    lines = [
        "你将观看一个视频并根据视频内容和记忆中的信息回答单选题。",
        "请只输出最终答案的选项字母（例如：A），不要输出解释。",
        ""
    ]

    if retrieved_memories:
        lines.append("相关信息：")
        for i, memory in enumerate(retrieved_memories):
            lines.append(f"[记忆{i+1}] {memory}")
        lines.append("")

    lines.append(f"问题：{question.strip()}")
    lines.append("选项：")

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


def extract_video_segments_with_captions(video_path: str, num_segments: int = 10):
    """提取视频片段并生成语义描述用于记忆库."""
    try:
        from decord import VideoReader, cpu
        import cv2

        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        fps = vr.get_avg_fps() if hasattr(vr, 'get_avg_fps') else 30
        duration = total_frames / fps

        segment_duration = duration / num_segments
        segments = []

        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, duration)

            start_frame = int(start_time * fps)
            end_frame = min(int(end_time * fps), total_frames - 1)

            if end_frame > start_frame:
                mid_frame = (start_frame + end_frame) // 2
                key_frame_idx = min(mid_frame, total_frames - 1)

                frame = vr[key_frame_idx].asnumpy()
                pil_frame = Image.fromarray(frame)

                caption = f"Video segment ({start_time:.1f}s-{end_time:.1f}s): Content covering temporal interval"

                # 与 AdvancedMemoryBank(embedding_dim=384) 一致，使用 384 维
                temporal_pos = start_time / duration
                embedding = np.concatenate([
                    np.sin(temporal_pos * np.pi * np.arange(1, 193)),
                    np.cos(temporal_pos * np.pi * np.arange(1, 193))
                ]).astype(np.float32)
            else:
                frame = vr[0].asnumpy()
                pil_frame = Image.fromarray(frame)
                caption = f"Video segment ({start_time:.1f}s-{end_time:.1f}s): Short video content"
                embedding = np.random.randn(384).astype(np.float32)

            memory_item = MemoryItem(
                id=f"{os.path.basename(video_path).replace('.mp4', '')}_{i:03d}",
                timestamp=start_time,
                start_time=start_time,
                end_time=end_time,
                content=caption,
                embedding=embedding,
                relevance_score=0.5
            )

            segments.append(memory_item)

        return segments
    except ImportError:
        print("decord not available, falling back to basic segment extraction")
        return [MemoryItem(f"dummy_{i:03d}", i*10.0, i*10.0, (i+1)*10.0,
                          f"Dummy caption for segment {i}", np.random.randn(384).astype(np.float32), 0.5)
                for i in range(5)]
    except Exception as e:
        print(f"Error extracting segments: {e}, using fallback")
        return [MemoryItem(f"dummy_{i:03d}", i*10.0, i*10.0, (i+1)*10.0,
                          f"Error fallback for segment {i}", np.random.randn(384).astype(np.float32), 0.3)
                for i in range(3)]


def embed_text(text: str, embedder_model) -> np.ndarray:
    """使用 sentence transformer 创建文本嵌入."""
    embedding = embedder_model.encode([text])[0]
    return embedding.astype(np.float32)


def encode_video_to_base64_frames(video_path: str, max_frames: int = 32, target_fps: float = 1.0):
    """用 decord 从视频中按 fps 抽帧，返回 base64 JPEG 列表."""
    from decord import VideoReader, cpu
    
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    frame_interval = max(1, int(video_fps / target_fps))
    frame_indices = list(range(0, total_frames, frame_interval))
    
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


def query_vllm_with_video(
    client: OpenAI,
    model: str,
    video_path: str,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
    max_frames: int = 32,
    target_fps: float = 1.0,
):
    """调用 vLLM OpenAI-compatible Chat API 进行视频问答."""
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


def main():
    parser = argparse.ArgumentParser(description="CG-Bench 评测 - Memory 方案")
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

    parser.add_argument("--max_frames", type=int, default=32,
                        help="最多传多少帧")
    parser.add_argument("--target_fps", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--top_k_memories", type=int, default=5,
                        help="检索的 top-k 记忆数")
    parser.add_argument("--num_segments", type=int, default=10,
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

    # 初始化 SentenceTransformer 用于记忆嵌入
    print("Loading sentence transformer for memory operations...")
    embedder_model = SentenceTransformer('all-MiniLM-L6-v2')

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
                # 创建记忆库并添加视频片段
                memory_bank = AdvancedMemoryBank(embedding_dim=384)
                segments = extract_video_segments_with_captions(video_path, num_segments=args.num_segments)
                
                for seg in segments:
                    memory_bank.add_memory(seg)

                # 检索相关记忆
                query_embedding = embed_text(question, embedder_model)
                retrieved_memories = memory_bank.retrieve(query_embedding, k=args.top_k_memories)

                # 构建包含记忆的 prompt
                memory_texts = [mem.content for mem in retrieved_memories]
                prompt = build_prompt(question, choices, memory_texts)

                # 调用 vLLM
                prediction_text = query_vllm_with_video(
                    client=client,
                    model=args.model,
                    video_path=video_path,
                    prompt=prompt,
                    max_tokens=args.max_new_tokens,
                    max_frames=args.max_frames,
                    target_fps=args.target_fps,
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
                "retrieved_memories": len(retrieved_memories),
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
            print(f"  -> pred={pred_letter} gt={right_answer} memories={len(retrieved_memories)}")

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
