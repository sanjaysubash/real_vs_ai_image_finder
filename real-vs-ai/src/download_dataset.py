"""Copilot Header: Kaggle download helper for real-vs-ai project.
Downloads and unzips a specified Kaggle dataset into ./dataset/ when --kaggle is used.
If not provided, prints instructions for manual dataset placement.
"""
from __future__ import annotations
import argparse
import os
import subprocess
import logging
logger = logging.getLogger(__name__)

DEFAULT_PATH = "dataset"


def run_kaggle_download(slug: str, out_dir: str) -> None:
    cmd = [
        "kaggle", "datasets", "download", "-d", slug, "--unzip", "-p", out_dir
    ]
    logger.info(f"Running: {' '.join(cmd)}")
    try:
        subprocess.check_call(cmd)
        logger.info("Download complete.")
    except FileNotFoundError:
        logger.error("kaggle CLI not found. Install with: pip install kaggle and configure API token.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Kaggle download failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download dataset or show manual instructions.")
    parser.add_argument("--kaggle", action="store_true", help="Use Kaggle CLI to download")
    parser.add_argument("--slug", type=str, default="", help="Kaggle dataset slug user/dataset")
    parser.add_argument("--out", type=str, default=DEFAULT_PATH, help="Output directory")
    args = parser.parse_args()

    if args.kaggle:
        if not args.slug:
            parser.error("--slug is required when --kaggle is used.")
        os.makedirs(args.out, exist_ok=True)
        run_kaggle_download(args.slug, args.out)
    else:
        print("Manual dataset instructions:\n")
        print("Create directories and place images:\n")
        print("  dataset/real/ <photographic images>\n  dataset/ai/ <AI-generated images>")
        print("Then run training: python src/train.py --data dataset --epochs 1")


if __name__ == "__main__":
    main()
