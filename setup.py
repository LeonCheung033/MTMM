#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from sentence_transformers import SentenceTransformer
from pathlib import Path
import subprocess
import sys

def install_dependencies():
    """Install required packages"""
    print("Installing required dependencies...")

    packages = [
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "sentence-transformers",
        "faiss-cpu",
        "decord",
        "opencv-python",
        "datasets",
        "accelerate",
        "huggingface_hub",
        "pillow",
        "numpy",
        "ftfy",
        "regex",
        "tqdm"
    ]

    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ Installed {package}")
        except subprocess.CalledProcessError:
            print(f"⚠ Failed to install {package}")

def download_models():
    """Download required models to local directory"""

    print("Creating models directory...")
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # Download Qwen3-VL model and processor
    model_name = "Qwen/Qwen3-VL-8B-Instruct"
    print(f"Downloading Qwen3-VL model: {model_name}...")

    model_path = models_dir / "qwen3-vl-8b-instruct"
    processor_path = models_dir / "qwen3-vl-8b-instruct-processor"

    if not model_path.exists():
        print(f"Downloading model to {model_path}...")
        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        model.save_pretrained(model_path)
        print("✓ Model downloaded successfully!")
    else:
        print("✓ Model already exists, skipping download.")

    if not processor_path.exists():
        print(f"Downloading processor to {processor_path}...")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        processor.save_pretrained(processor_path)
        print("✓ Processor downloaded successfully!")
    else:
        print("✓ Processor already exists, skipping download.")

    # Download sentence transformer model
    print("Downloading sentence transformer model...")
    st_model_path = models_dir / "all-minilm-l6-v2"
    if not st_model_path.exists():
        print(f"Downloading SentenceTransformer model to {st_model_path}...")
        embedder = SentenceTransformer('all-MiniLM-L6-v2')
        embedder.save(st_model_path)
        print("✓ Sentence transformer model downloaded successfully!")
    else:
        print("✓ Sentence transformer model already exists, skipping download.")

    print("\n" + "="*50)
    print("ALL MODELS DOWNLOADED SUCCESSFULLY!")
    print("="*50)
    print("Models saved to 'models/' directory")
    print("\nTo run experiments, use:")
    print("  python run_experiments.py --limit 10  # Quick test")
    print("  python run_experiments.py --limit 0   # Full evaluation")

if __name__ == "__main__":
    print("Setting up MTMM project...")
    print("This will install dependencies and download required models (~15GB)")
    response = input("Continue? (y/N): ")
    if response.lower() == 'y':
        install_dependencies()
        download_models()
        print("\nSetup completed! You're ready to run experiments.")
    else:
        print("Setup cancelled.")