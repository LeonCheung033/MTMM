# CG-Bench 评测脚本

## 概述

本目录包含三个 CG-Bench 评测脚本，通过 vLLM OpenAI-compatible API 调用 Qwen3-VL 模型进行视频问答：

1. **`run_cgbench_vllm.py`** - 基础版本：直接使用视频帧进行问答
2. **`run_cgbench_rag.py`** - RAG 版本：使用 CLIP 检索相关视频片段后问答
3. **`run_cgbench_memory.py`** - Memory 版本：使用记忆库存储和检索视频信息后问答

## 前置条件

1. **启动 vLLM 服务**:
   ```bash
   bash script/serve_qwen3vl_vllm.sh
   ```

2. **安装依赖**:
   ```bash
   # 基础版本
   pip install openai decord Pillow tqdm
   
   # RAG 版本（额外需要）
   pip install clip torch opencv-python
   
   # Memory 版本（额外需要）
   pip install sentence-transformers faiss-cpu
   ```

3. **数据集准备**（可选）:
   - 脚本会自动从压缩包中查找视频文件，无需手动解压
   - 如果想一次性解压所有视频文件以提高性能，可以运行：
     ```bash
     python script_cgbench/extract_cgbench_videos.py --data_root CG-Bench-data
     ```

## 使用方法

### 1. 基础版本 (run_cgbench_vllm.py)

```bash
python script_cgbench/run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_vllm.json \
    --limit 1
```

### 2. RAG 版本 (run_cgbench_rag.py)

使用 CLIP 检索相关视频片段，然后进行问答：

```bash
python script_cgbench/run_cgbench_rag.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_rag.json \
    --limit 1 \
    --top_k_segments 3 \
    --num_segments 5
```

**RAG 特有参数：**
- `--top_k_segments`: 检索的 top-k 片段数（默认 3）
- `--num_segments`: 视频分割的片段数（默认 5）

### 3. Memory 版本 (run_cgbench_memory.py)

使用记忆库存储和检索视频信息，然后进行问答：

```bash
python script_cgbench/run_cgbench_memory.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_memory.json \
    --limit 1 \
    --top_k_memories 5 \
    --num_segments 10
```

**Memory 特有参数：**
- `--top_k_memories`: 检索的 top-k 记忆数（默认 5）
- `--num_segments`: 视频分割的片段数（默认 10）

### 通用参数说明

所有脚本都支持以下参数：

- `--data_root`: CG-Bench 数据集根目录（包含 `cgbench.json` 和视频文件）
- `--json_file`: JSON 标注文件名，默认为 `cgbench.json`（可选 `cgbench_mini.json`）
- `--out`: 输出 JSON 文件路径（单个 JSON 数组格式）
- `--limit`: 限制评测样本数（调试用）
- `--start_index`: 从指定索引开始处理（用于跳过前面的样本）
- `--skip_missing`: 自动跳过找不到视频文件的样本，继续处理下一个
- `--api_base`: vLLM API base URL，默认 `http://localhost:8000/v1`
- `--model`: 模型名称，默认 `qwen3-vl`
- `--max_frames`: 最多传多少帧，默认 32（需满足帧数×每帧约1k tokens + 文本 < vLLM max_model_len）
- `--target_fps`: 目标帧率，默认 1.0
- `--max_new_tokens`: 最大生成 token 数，默认 128

### 示例

```bash
# 测试单个样本
python script_cgbench/run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_test.json \
    --limit 1

# 使用 mini 数据集
python script_cgbench/run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --json_file cgbench_mini.json \
    --out outputs/cgbench_mini.json \
    --limit 10

# 并发评测（加速）
python script_cgbench/run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_full.json \
    --concurrency 4 \
    --max_frames 64

# 跳过找不到文件的样本（数据集可能不完整）
python script_cgbench/run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_skip.json \
    --skip_missing \
    --limit 100

# 从指定索引开始处理（用于跳过前面的样本）
python script_cgbench/run_cgbench_vllm.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_test.json \
    --start_index 10 \
    --limit 1

# RAG 版本示例
python script_cgbench/run_cgbench_rag.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_rag.json \
    --limit 10 \
    --top_k_segments 3

# Memory 版本示例
python script_cgbench/run_cgbench_memory.py \
    --data_root CG-Bench-data \
    --out outputs/cgbench_memory.json \
    --limit 10 \
    --top_k_memories 5
```

## 输出格式

输出为单个 JSON 数组，每个元素包含：

```json
{
  "qid": 26,
  "video_uid": "BV1s94y1G7RD",
  "question": "...",
  "prediction": "C",
  "prediction_text": "...",
  "right_answer": "C",
  "choices": [...],
  "answer": "corn",
  "clue_intervals": [[5, 7]],
  "domain": "Life Record",
  "sub_category": "Entity Perception",
  "duration": 1980
}
```

## 视频文件查找逻辑

脚本会按以下顺序查找视频文件：

1. **已解压的文件**：
   - `{video_uid}.mp4`（如 `BV1s94y1G7RD.mp4`）
   - `{qid}.mp4`（如 `26.mp4`）
   - 遍历目录查找完全匹配的文件名

2. **压缩包中的文件**：
   - 如果已解压的文件不存在，脚本会自动在所有 `.zip` 压缩包中查找 `{video_uid}.mp4`
   - 找到后会自动解压到临时目录进行处理
   - 处理完成后自动清理临时文件

**注意**：CG-Bench 数据集的视频文件通常存储在压缩包中（如 `video_chunk_*.zip` 或 `clue_video_chunk_*.zip`），脚本会自动处理这种情况。

## 解压视频文件（可选）

如果你想一次性解压所有视频文件以提高性能，可以使用解压脚本：

```bash
# 解压所有压缩包中的视频文件
python script_cgbench/extract_cgbench_videos.py --data_root CG-Bench-data

# 如果文件已存在，默认会跳过。如果想覆盖，使用 --overwrite
python script_cgbench/extract_cgbench_videos.py --data_root CG-Bench-data --overwrite
```

解压后，脚本会优先使用已解压的文件，避免每次临时解压的开销。

## 注意事项

- 确保 vLLM 服务已启动并运行在指定端口
- `max_frames` 参数需要根据 vLLM 的 `max_model_len` 设置合理值
- **视频文件查找**：
  - 脚本会自动查找已解压的视频文件（优先）
  - 如果找不到，会自动在所有压缩包中查找并临时解压
  - 处理完成后会自动清理临时文件
  - **注意**：如果视频文件在压缩包中，首次访问需要解压时间（每个文件约几秒）
  - **性能优化**：如果想避免每次临时解压，可以预先解压所有文件：
    ```bash
    python script_cgbench/extract_cgbench_videos.py --data_root CG-Bench-data
    ```
- **数据集可能不完整**：如果遇到文件未找到的错误：
  - 使用 `--skip_missing` 选项自动跳过找不到文件的样本
  - 或使用 `--start_index` 从能找到文件的样本开始处理
  - 脚本会统计并报告文件未找到的数量
