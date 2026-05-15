#!/usr/bin/env python3
"""Run Wan2.2-TI2V-5B inference on a test set.

Reads a metadata.csv (with video, input_image, prompt columns) from the test set,
uses the first frame as the conditioning image, and generates videos with the
fine-tuned model.

Usage:
    # With fine-tuned checkpoint
    python scripts/inference_wan.py \
        --test_dir data/diffsynth_test/maze \
        --output_dir output/inference/maze \
        --checkpoint output/model/Wan2.2-TI2V-5B_full/epoch-1.safetensors

    # Base model only (no fine-tuned weights)
    python scripts/inference_wan.py \
        --test_dir data/diffsynth_test/maze \
        --output_dir output/inference/maze_base
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diffsynth.utils.data import save_video
from diffsynth.core import load_state_dict
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig

logger = logging.getLogger(__name__)

NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def load_pipeline(checkpoint: str | None = None, device: str = "cuda"):
    """Load Wan2.2-TI2V-5B pipeline, optionally with fine-tuned weights."""
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
            ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
            ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
        ],
    )

    if checkpoint:
        logger.info(f"Loading fine-tuned weights from {checkpoint}")
        state_dict = load_state_dict(checkpoint)
        pipe.dit.load_state_dict(state_dict)

    return pipe


def main():
    parser = argparse.ArgumentParser(description="Wan2.2-TI2V-5B inference on test set")
    parser.add_argument("--test_dir", type=str, required=True, help="Test set directory with metadata.csv")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for generated videos")
    parser.add_argument("--checkpoint", type=str, default=None, help="Fine-tuned checkpoint path (.safetensors)")
    parser.add_argument("--num_frames", type=int, default=41, help="Number of frames to generate")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=None, help="Max samples to run (default: all)")
    parser.add_argument("--metadata_csv", type=str, default="metadata.csv", help="Metadata CSV filename within test_dir")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    test_dir = Path(args.test_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "videos").mkdir(exist_ok=True)

    # Read test metadata
    csv_path = test_dir / args.metadata_csv
    with open(csv_path) as f:
        samples = list(csv.DictReader(f))

    if args.num_samples is not None:
        samples = samples[:args.num_samples]

    # Multi-GPU sharding via torchrun
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{rank}"
    if world_size > 1:
        samples = samples[rank::world_size]
        logger.info(f"[Rank {rank}/{world_size}] Processing {len(samples)} samples on {device}")
    else:
        logger.info(f"Running inference on {len(samples)} samples")

    # Load model
    pipe = load_pipeline(args.checkpoint, device=device)

    # Run inference
    results = []
    for i, row in enumerate(tqdm(samples, desc="Inference")):
        # Load input image (resolve relative paths against test_dir)
        image_path = row.get("input_image", "")
        if image_path:
            p = Path(image_path)
            if p.is_absolute() and p.exists():
                resolved = p
            elif p.exists():
                resolved = p
            else:
                resolved = test_dir / image_path
        else:
            resolved = None
        if resolved and resolved.exists():
            input_image = Image.open(resolved).resize((args.width, args.height))
        else:
            if image_path:
                logger.warning(f"Image not found: {image_path} (tried: {resolved})")
            input_image = None  # T2V mode
        prompt = row["prompt"]

        video = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            input_image=input_image,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            seed=args.seed + i,
            tiled=True,
        )

        # Save generated video
        video_stem = Path(row["video"]).stem
        out_path = output_dir / "videos" / f"{video_stem}.mp4"
        save_video(video, str(out_path), fps=args.fps, quality=5)

        results.append({
            "video_gt": row["video"],
            "video_gen": f"videos/{video_stem}.mp4",
            "input_image": image_path,
            "prompt": prompt,
        })

    # Save results metadata (per-rank files when using multi-GPU)
    suffix = f"_rank{rank}" if world_size > 1 else ""
    results_csv = output_dir / f"results{suffix}.csv"
    with open(results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_gt", "video_gen", "input_image", "prompt"])
        writer.writeheader()
        writer.writerows(results)

    logger.info(f"Done. {len(results)} videos saved to {output_dir}")


if __name__ == "__main__":
    main()
