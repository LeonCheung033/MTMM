#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
import clip
from pathlib import Path

def download_models():
    """Download required models to local directory"""

    print("Downloading Qwen3-VL model and processor...")
    model_name = "Qwen/Qwen3-VL-8B-Instruct"

    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    model_path = models_dir / "qwen3-vl"
    processor_path = models_dir / "qwen3-vl-processor"

    if not model_path.exists():
        print(f"Downloading model to {model_path}...")
        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        model.save_pretrained(model_path)
        print("Model downloaded successfully!")
    else:
        print("Model already exists, skipping download.")

    if not processor_path.exists():
        print(f"Downloading processor to {processor_path}...")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        processor.save_pretrained(processor_path)
        print("Processor downloaded successfully!")
    else:
        print("Processor already exists, skipping download.")

    print("\nDownloading CLIP model for vision processing...")
    clip_dir = models_dir / "clip-vit-b-32"
    if not clip_dir.exists():
        print(f"Downloading CLIP model to {clip_dir}...")
        clip_model, preprocess = clip.load("ViT-B/32")
        # Save the clip model (this requires some extra work)
        import pickle
        clip_save_data = {
            'model_state_dict': clip_model.state_dict(),
            'model_config': clip_model.visual.__dict__
        }
        with open(clip_dir.with_suffix('.pkl'), 'wb') as f:
            pickle.dump(clip_save_data, f)
        print("CLIP model download completed!")
    else:
        print("CLIP model already exists, skipping download.")

    print("\nAll required models have been downloaded!")
    print("Models saved to 'models/' directory")

if __name__ == "__main__":
    download_models()