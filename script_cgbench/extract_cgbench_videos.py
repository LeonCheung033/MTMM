#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
解压 CG-Bench 数据集中的所有视频文件

使用方法:
python script_cgbench/extract_cgbench_videos.py --data_root CG-Bench-data

这个脚本会将所有压缩包中的视频文件解压到 data_root 目录下。
"""

import argparse
import os
import zipfile
from tqdm import tqdm


def extract_all_videos(data_root: str, overwrite: bool = False):
    """
    解压所有压缩包中的视频文件到 data_root 目录
    
    参数:
        data_root: 数据集根目录
        overwrite: 是否覆盖已存在的文件
    """
    zip_files = sorted([f for f in os.listdir(data_root) if f.endswith('.zip')])
    
    if not zip_files:
        print(f"[INFO] 在 {data_root} 中没有找到压缩包文件")
        return
    
    print(f"[INFO] 找到 {len(zip_files)} 个压缩包文件")
    
    total_extracted = 0
    total_skipped = 0
    
    for zip_file in tqdm(zip_files, desc="解压进度"):
        zip_path = os.path.join(data_root, zip_file)
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                # 获取所有 mp4 文件
                mp4_files = [f for f in z.namelist() if f.endswith('.mp4')]
                
                for mp4_file in mp4_files:
                    # 获取文件名（去掉路径，处理可能的子目录结构）
                    filename = os.path.basename(mp4_file)
                    target_path = os.path.join(data_root, filename)
                    
                    # 检查文件是否已存在
                    if os.path.exists(target_path) and not overwrite:
                        total_skipped += 1
                        continue
                    
                    # 解压文件
                    try:
                        # 直接解压到目标位置
                        z.extract(mp4_file, data_root)
                        
                        # 如果压缩包中有子目录结构，需要移动文件到根目录
                        extracted_path = os.path.join(data_root, mp4_file)
                        if extracted_path != target_path:
                            if os.path.exists(extracted_path):
                                # 确保目标目录存在
                                os.makedirs(os.path.dirname(target_path) or data_root, exist_ok=True)
                                # 移动文件
                                if os.path.exists(target_path):
                                    os.remove(target_path)  # 如果目标已存在，先删除
                                os.rename(extracted_path, target_path)
                                # 清理空目录
                                try:
                                    dir_path = os.path.dirname(extracted_path)
                                    if dir_path != data_root and os.path.exists(dir_path):
                                        os.rmdir(dir_path)
                                except:
                                    pass
                        
                        total_extracted += 1
                    except Exception as e:
                        print(f"[WARNING] 解压失败 {mp4_file}: {e}")
                        
        except Exception as e:
            print(f"[ERROR] 无法读取压缩包 {zip_file}: {e}")
    
    print(f"\n[INFO] 解压完成!")
    print(f"  解压文件数: {total_extracted}")
    print(f"  跳过文件数: {total_skipped} (已存在)")
    print(f"  视频文件现在在: {data_root}")


def main():
    parser = argparse.ArgumentParser(
        description="解压 CG-Bench 数据集中的所有视频文件"
    )
    parser.add_argument("--data_root", type=str, required=True,
                        help="CG-Bench 数据集根目录")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的文件")
    
    args = parser.parse_args()
    
    # 解析相对路径
    data_root = args.data_root
    if not os.path.isabs(data_root):
        _script_dir = os.path.dirname(os.path.abspath(__file__))
        _project_root = os.path.dirname(_script_dir)
        _candidate = os.path.join(_project_root, data_root)
        if os.path.isdir(_candidate):
            data_root = os.path.abspath(_candidate)
        else:
            data_root = os.path.abspath(data_root)
    
    print(f"[INFO] 数据根目录: {data_root}")
    
    extract_all_videos(data_root, args.overwrite)


if __name__ == "__main__":
    main()
