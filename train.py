"""
train.py — Train the Sequential_9 model and save it to disk.
Run this ONCE before launching the Streamlit UI.

Usage:
    python train.py
    python train.py --epochs 80 --samples 80000
"""

import os
import sys
import argparse
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from environment import DroneEnvironment
from model import train_model, build_sequential_9

MODEL_SAVE_PATH = "sequential_9_model.keras"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",  type=int, default=60,
                   help="Number of training epochs (default: 60)")
    p.add_argument("--samples", type=int, default=50000,
                   help="Training samples to generate (default: 50000)")
    p.add_argument("--save-path", type=str, default=MODEL_SAVE_PATH,
                   help=f"Where to save the model (default: {MODEL_SAVE_PATH})")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 55)
    print("   Autonomous Drone Path Planning — Model Training")
    print("=" * 55)

    # Build environment
    env = DroneEnvironment(seed=42)

    # Train and save
    model, history = train_model(
        env,
        epochs=args.epochs,
        n_samples=args.samples,
        save_path=args.save_path,
    )

    print(f"\n✅  Model saved to:  {args.save_path}")
    print("    You can now launch the Streamlit UI:")
    print("    streamlit run app.py\n")

    return model, history


if __name__ == "__main__":
    main()
