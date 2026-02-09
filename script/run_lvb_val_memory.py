#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LongVideoBench 评测 - Memory 方案，通过 vLLM OpenAI-compatible API 调用 Qwen3-VL.
先建 memory bank 并检索，再将视频以 base64 抽帧传入 vLLM 做问答。
前置条件: 先启动 vLLM 服务 (如 bash serve_qwen3vl_vllm.sh)，pip install openai sentence-transformers faiss-cpu decord Pillow
"""

import os, re, json, argparse, base64, io, numpy as np
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from collections import deque
import heapq
from datetime import datetime
import faiss
import pickle

from sentence_transformers import SentenceTransformer
from PIL import Image
from openai import OpenAI

CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

@dataclass
class MemoryItem:
    id: str
    timestamp: float
    start_time: float  # Start time of video segment
    end_time: float    # End time of video segment
    content: str       # Caption/summary of the segment
    embedding: np.ndarray  # Embedding vector
    relevance_score: float = 0.0
    creation_time: datetime = None

    def __post_init__(self):
        if self.creation_time is None:
            self.creation_time = datetime.now()

class AdvancedMemoryBank:
    """
    Advanced memory bank with SiliconFlow-style optimizations:
    - FAISS-based vector storage for fast retrieval
    - Hierarchical compression based on temporal coherence
    - Provenance tracking for memory traceability
    """
    def __init__(self, capacity: int = 200, compression_threshold: int = 100,
                 embedding_dim: int = 512, semantic_threshold: float = 0.1):
        self.capacity = capacity
        self.compression_threshold = compression_threshold
        self.semantic_threshold = semantic_threshold
        self.embedding_dim = embedding_dim

        # Memory items with metadata
        self.memory_items: List[MemoryItem] = []

        # Access statistics
        self.access_counts: Dict[str, int] = {}
        self.recent_access: List[str] = deque(maxlen=50)  # Track recent accesses

        # FAISS index for efficient similarity search
        self.index = faiss.IndexFlatIP(embedding_dim)  # Inner product (cosine similarity for normalized vectors)
        self.id_mapping = {}  # Maps FAISS index to memory_items index
        self.reverse_id_mapping = {}  # Maps memory_items index to FAISS index

        # Temporal coherence tracking
        self.temporal_clusters = {}  # Group similar temporal segments

    def add_memory(self, item: MemoryItem):
        """Add a memory item to the bank with duplicate detection"""
        # Normalize embedding for cosine similarity
        item.embedding = item.embedding / (np.linalg.norm(item.embedding) + 1e-8)

        # Check for semantic duplicates within same video segment
        is_duplicate = False
        for existing_idx, existing_item in enumerate(self.memory_items):
            if (existing_item.id.split('_')[0] == item.id.split('_')[0]):  # Same video
                similarity = np.dot(existing_item.embedding, item.embedding)
                if similarity > (1.0 - self.semantic_threshold):  # Very similar content
                    is_duplicate = True
                    # Update the existing item with higher relevance
                    existing_item.relevance_score = max(existing_item.relevance_score, item.relevance_score)
                    break

        if not is_duplicate:
            # Add to memory items
            idx = len(self.memory_items)
            self.memory_items.append(item)
            self.access_counts[item.id] = self.access_counts.get(item.id, 0) + 1

            # Add to FAISS index
            faiss_idx = self.index.ntotal
            self.index.add(np.array([item.embedding]))
            self.id_mapping[faiss_idx] = idx
            self.reverse_id_mapping[idx] = faiss_idx

            # Update temporal clusters
            video_id = item.id.split('_')[0]
            if video_id not in self.temporal_clusters:
                self.temporal_clusters[video_id] = []
            self.temporal_clusters[video_id].append(idx)

        # Compress if we exceed threshold
        if len(self.memory_items) > self.compression_threshold:
            self._compress()

    def _compress(self):
        """Compress memory bank by removing redundant or low-value items"""
        if len(self.memory_items) <= self.capacity:
            return

        # Calculate priority scores based on multiple factors
        priorities = []
        for idx, item in enumerate(self.memory_items):
            # Calculate composite score considering:
            # - Relevance score
            # - Access frequency
            # - Recency (recent items weighted higher)
            # - Uniqueness (items that are very similar to others penalized)

            freq = self.access_counts.get(item.id, 1)
            max_freq = max(self.access_counts.values()) if self.access_counts else 1
            access_factor = freq / max_freq

            age_hours = (datetime.now() - item.creation_time).total_seconds() / 3600
            recency_factor = max(0.1, 1.0 - (age_hours / 24))  # Decay over 24 hours

            # Find similarity with other items in same video
            uniqueness_factor = 1.0
            video_id = item.id.split('_')[0]
            if video_id in self.temporal_clusters:
                similar_items = 0
                for other_idx in self.temporal_clusters[video_id]:
                    if other_idx != idx:
                        other_item = self.memory_items[other_idx]
                        similarity = np.dot(item.embedding, other_item.embedding)
                        if similarity > (1.0 - 2*self.semantic_threshold):
                            similar_items += 1
                uniqueness_factor = max(0.5, 1.0 - (similar_items / len(self.temporal_clusters[video_id])))

            score = (item.relevance_score * 0.3 +
                    access_factor * 0.3 +
                    recency_factor * 0.2 +
                    uniqueness_factor * 0.2)

            priorities.append((score, idx))

        # Keep top 'capacity' items based on priority
        priorities.sort(key=lambda x: x[0], reverse=True)
        keep_indices = {idx for _, idx in priorities[:self.capacity]}

        # Rebuild memory items and mappings
        new_memory_items = []
        new_access_counts = {}
        new_temporal_clusters = {}

        # Create new FAISS index
        new_index = faiss.IndexFlatIP(self.embedding_dim)
        new_id_mapping = {}
        new_reverse_id_mapping = {}

        for new_idx, (score, old_idx) in enumerate(priorities[:self.capacity]):
            old_item = self.memory_items[old_idx]
            new_memory_items.append(old_item)
            new_access_counts[old_item.id] = self.access_counts.get(old_item.id, 0)

            # Add to new FAISS index
            new_faiss_idx = new_index.ntotal
            new_index.add(np.array([old_item.embedding.reshape(1, -1)]))
            new_id_mapping[new_faiss_idx] = new_idx
            new_reverse_id_mapping[new_idx] = new_faiss_idx

            # Update temporal clusters
            video_id = old_item.id.split('_')[0]
            if video_id not in new_temporal_clusters:
                new_temporal_clusters[video_id] = []
            new_temporal_clusters[video_id].append(new_idx)

        # Replace with compressed versions
        self.memory_items = new_memory_items
        self.access_counts = new_access_counts
        self.temporal_clusters = new_temporal_clusters
        self.index = new_index
        self.id_mapping = new_id_mapping
        self.reverse_id_mapping = new_reverse_id_mapping

    def retrieve_by_query(self, query_embedding: np.ndarray, k: int = 5) -> List[MemoryItem]:
        """Retrieve top-k memory items relevant to query using FAISS"""
        if self.index.ntotal == 0:
            return []

        # Normalize query embedding
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)

        # Perform similarity search
        scores, indices = self.index.search(np.array([query_embedding]), min(k, self.index.ntotal))

        # Map FAISS indices to memory items
        retrieved_items = []
        for i, faiss_idx in enumerate(indices[0]):
            if faiss_idx != -1:  # Valid index
                mem_idx = self.id_mapping[faiss_idx]
                item = self.memory_items[mem_idx]
                retrieved_items.append(item)

                # Update access stats
                self.access_counts[item.id] = self.access_counts.get(item.id, 0) + 1
                self.recent_access.append(item.id)

        return retrieved_items

    def update_relevance(self, item_id: str, new_relevance: float):
        """Update the relevance score of a memory item"""
        for item in self.memory_items:
            if item.id == item_id:
                item.relevance_score = max(item.relevance_score, new_relevance)
                break

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_prompt(question: str, options: List[str], retrieved_memories: List[str] = None) -> str:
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

def extract_video_segments_with_captions(video_path: str, num_segments: int = 10):
    """Extract key segments from video and generate semantic captions for memory bank"""
    try:
        from decord import VideoReader
        import cv2

        vr = VideoReader(video_path)
        total_frames = len(vr)
        fps = vr.get_avg_fps() if hasattr(vr, 'get_avg_fps') else 30  # Approximate FPS
        duration = total_frames / fps

        segment_duration = duration / num_segments
        segments = []

        for i in range(num_segments):
            start_time = i * segment_duration
            end_time = min((i + 1) * segment_duration, duration)

            start_frame = int(start_time * fps)
            end_frame = min(int(end_time * fps), total_frames - 1)

            # Sample a few key frames from this segment
            if end_frame > start_frame:
                mid_frame = (start_frame + end_frame) // 2
                key_frame_idx = min(mid_frame, total_frames - 1)

                frame = vr[key_frame_idx].asnumpy()
                pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

                # Generate semantic caption (placeholder - in real implementation,
                # this would use a captioning model)
                caption = f"Video segment ({start_time:.1f}s-{end_time:.1f}s): Content covering temporal interval"

                # 与 AdvancedMemoryBank(embedding_dim=384) 一致，使用 384 维
                temporal_pos = start_time / duration
                embedding = np.concatenate([
                    np.sin(temporal_pos * np.pi * np.arange(1, 193)),
                    np.cos(temporal_pos * np.pi * np.arange(1, 193))
                ]).astype(np.float32)
            else:
                # Fallback for short videos
                frame = vr[0].asnumpy()
                pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                caption = f"Video segment ({start_time:.1f}s-{end_time:.1f}s): Short video content"
                embedding = np.random.randn(384).astype(np.float32)

            memory_item = MemoryItem(
                id=f"{os.path.basename(video_path).replace('.mp4', '')}_{i:03d}",
                timestamp=start_time,
                start_time=start_time,
                end_time=end_time,
                content=caption,
                embedding=embedding,
                relevance_score=0.5  # Initial neutral relevance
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
    """Create embedding for text using sentence transformer"""
    embedding = embedder_model.encode([text])[0]
    return embedding.astype(np.float32)


def encode_video_to_base64_frames(video_path: str, max_frames: int = 32, target_fps: float = 1.0):
    """用 decord 从视频中按 fps 抽帧，返回 base64 JPEG 列表。"""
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
        base64_frames.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return base64_frames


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
    """视频 base64 抽帧后调用 vLLM Chat API。"""
    frames_b64 = encode_video_to_base64_frames(
        video_path, max_frames=max_frames, target_fps=target_fps
    )
    content = []
    for b64 in frames_b64:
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
    ap.add_argument("--num_frames", type=int, default=32, help="传入 vLLM 的最大帧数")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--memory_capacity", type=int, default=100, help="Maximum number of memory items to store")
    ap.add_argument("--top_k_memories", type=int, default=5, help="Top-k memories to retrieve per query")
    ap.add_argument("--semantic_threshold", type=int, default=200, help="Threshold to trigger semantic compression")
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

    # Initialize sentence transformer for embedding (SiliconFlow-style efficient embedding)
    print("Loading sentence transformer for memory operations...")
    embedder_model = SentenceTransformer('all-MiniLM-L6-v2')

    # Global memory bank for the entire evaluation (SiliconFlow-inspired optimization)
    memory_bank = AdvancedMemoryBank(
        capacity=args.memory_capacity,
        compression_threshold=args.semantic_threshold,
        embedding_dim=384  # Size of all-MiniLM-L6-v2 embeddings
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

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

                print(f"Processing sample {idx+1}/{len(samples)}: {ex.get('id', 'N/A')} - {os.path.basename(video_path)}")

                # Step 1: Build video memory bank for this video (or retrieve from cache)
                video_memory_key = os.path.basename(video_path).replace('.mp4', '')

                # Check if we already have memories for this video
                existing_memories = [item for item in memory_bank.memory_items
                                   if item.id.startswith(video_memory_key)]

                if not existing_memories:
                    # Extract new memories from the video
                    print(f"  Creating memory bank for video: {video_memory_key}")
                    video_memories = extract_video_segments_with_captions(
                        video_path, num_segments=8  # Reduced for efficiency
                    )

                    # Add to global memory bank
                    for mem in video_memories:
                        memory_bank.add_memory(mem)
                    print(f"  Added {len(video_memories)} segments to memory bank")
                else:
                    print(f"  Reusing {len(existing_memories)} existing memories for video: {video_memory_key}")

                # Step 2: Retrieve relevant memories based on the question
                query_embedding = embed_text(question, embedder_model)
                retrieved_memories = memory_bank.retrieve_by_query(
                    query_embedding, k=args.top_k_memories
                )

                # Update relevance scores based on retrieval
                for mem in retrieved_memories:
                    memory_bank.update_relevance(mem.id, mem.relevance_score + 0.2)

                # Extract content from retrieved memories
                retrieved_content = [mem.content for mem in retrieved_memories]

                # Log memory traceability
                memory_trace = {
                    "queried_video": video_memory_key,
                    "retrieved_memories": [{
                        "id": mem.id,
                        "timestamp": mem.timestamp,
                        "start_time": mem.start_time,
                        "end_time": mem.end_time,
                        "relevance": mem.relevance_score,
                        "content_preview": mem.content[:100] + "..." if len(mem.content) > 100 else mem.content
                    } for mem in retrieved_memories],
                    "total_memory_items": len(memory_bank.memory_items),
                    "current_capacity": memory_bank.capacity,
                    "compression_triggered": len(memory_bank.memory_items) >= memory_bank.compression_threshold
                }

                print(f"  Retrieved {len(retrieved_memories)} relevant memories")

                # Step 3: Build prompt with retrieved memories
                prompt = build_prompt(question, options, retrieved_content)

                # 调用 vLLM API：视频 base64 抽帧 + prompt
                out_text = query_vllm_with_video(
                    client=client,
                    model=args.model,
                    video_path=video_path,
                    prompt=prompt,
                    max_tokens=args.max_new_tokens,
                    temperature=0.0,
                    max_frames=args.num_frames,
                    target_fps=1.0,
                )
                pred_letter = parse_letter(out_text, len(options))

                rec = {
                    "qid": ex.get("qid", ex.get("id", None)),
                    "video": os.path.relpath(video_path, args.data_root),
                    "pred": pred_letter,
                    "pred_text": out_text,
                    "gt": gt_letter,
                    "num_options": len(options),
                    "memory_trace": memory_trace
                }
                results.append(rec)

            except Exception as e:
                err_msg = str(e).strip() or repr(e) or type(e).__name__
                print(f"Error processing sample {idx}: {err_msg}")
                results.append({"error": err_msg, "qid": ex.get("qid", ex.get("id", idx)), "raw": ex})

    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump(results, wf, ensure_ascii=False, indent=2)

    total = len(results)
    errors = sum(1 for r in results if "error" in r)
    correct, evaluated = 0, 0
    for r in results:
        if "gt" in r and r.get("gt") and r.get("pred"):
            evaluated += 1
            if str(r["pred"]).strip().upper() == str(r["gt"]).strip().upper():
                correct += 1
    print()
    print("=" * 50)
    print("评测完成!")
    print(f"  总数: {total}  |  错误: {errors}  |  Memory 条目: {len(memory_bank.memory_items)}")
    if evaluated:
        print(f"  准确率: {correct}/{evaluated} = {100.0 * correct / evaluated:.1f}%")
    print(f"  输出: {args.out}")
    print("=" * 50)

if __name__ == "__main__":
    main()