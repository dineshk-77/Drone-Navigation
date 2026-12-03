"""
Sequential_9 Model — Deep Neural Network for Waypoint Prediction
9-layer Sequential architecture as referenced in the paper.
"""

import numpy as np
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from typing import Tuple, List


# ─────────────────────────────────────────────────────────────────────────────
# Model definition
# ─────────────────────────────────────────────────────────────────────────────

def build_sequential_9(input_dim: int = 14, output_dim: int = 2,
                        dropout_rate: float = 0.2) -> keras.Model:
    """
    'Sequential_9' — 9-layer fully-connected network.

    Architecture
    ────────────
    Layer 0 : Input  (input_dim,)
    Layer 1 : Dense 256  + BatchNorm + ReLU                [trainable]
    Layer 2 : Dropout(dropout_rate)
    Layer 3 : Dense 512  + BatchNorm + ReLU                [trainable]
    Layer 4 : Dropout(dropout_rate)
    Layer 5 : Dense 512  + BatchNorm + ReLU                [trainable]
    Layer 6 : Dropout(dropout_rate)
    Layer 7 : Dense 256  + BatchNorm + ReLU                [trainable]
    Layer 8 : Dense 128  + ReLU                            [trainable]
    Layer 9 : Dense output_dim (linear)                    [trainable]

    Input features (14-D)
    ─────────────────────
    [0-1]   current position  (x, y)
    [2-3]   goal position     (x, y)
    [4-5]   relative vector   goal - current
    [6]     distance to goal
    [7-11]  distance to each of the 5 obstacles (surface clearance)
    [12-13] normalised direction to goal

    Output: predicted next-step offset (Δx, Δy)
    """
    model = keras.Sequential([
        # Input
        layers.Input(shape=(input_dim,), name="state_input"),

        # Layer 1
        layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4), name="dense_1"),
        layers.BatchNormalization(name="bn_1"),
        layers.Activation("relu", name="relu_1"),
        layers.Dropout(dropout_rate, name="drop_1"),

        # Layer 2
        layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4), name="dense_2"),
        layers.BatchNormalization(name="bn_2"),
        layers.Activation("relu", name="relu_2"),
        layers.Dropout(dropout_rate, name="drop_2"),

        # Layer 3
        layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4), name="dense_3"),
        layers.BatchNormalization(name="bn_3"),
        layers.Activation("relu", name="relu_3"),
        layers.Dropout(dropout_rate, name="drop_3"),

        # Layer 4
        layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4), name="dense_4"),
        layers.BatchNormalization(name="bn_4"),
        layers.Activation("relu", name="relu_4"),

        # Layer 5
        layers.Dense(128, name="dense_5"),
        layers.Activation("relu", name="relu_5"),

        # Output (Layer 6 counting dense layers → Sequential_9 total layers)
        layers.Dense(output_dim, name="output"),
    ], name="Sequential_9")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(current: np.ndarray, goal: np.ndarray,
                     obstacles, env_size: Tuple[float, float] = (120.0, 100.0)) -> np.ndarray:
    """Build normalised 14-D feature vector."""
    W, H = env_size
    norm_cur  = current / np.array([W, H])
    norm_goal = goal    / np.array([W, H])
    rel       = norm_goal - norm_cur
    dist_goal = np.linalg.norm(rel)
    dir_goal  = rel / (dist_goal + 1e-8)

    obs_dists = np.array([obs.distance_to_point(current) / np.sqrt(W**2 + H**2)
                          for obs in obstacles])  # (5,)

    return np.concatenate([norm_cur, norm_goal, rel,
                           [dist_goal], obs_dists, dir_goal])   # (14,)


# ─────────────────────────────────────────────────────────────────────────────
# Training data generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_training_data(env, n_samples: int = 50_000,
                           step_size: float = 3.0,
                           safety: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate (feature, label) pairs using a greedy-with-repulsion expert policy.
    Label = normalised Δ(x,y) step toward goal while avoiding obstacles.
    """
    X, Y = [], []
    for _ in range(n_samples):
        start   = env.sample_random_valid(safety)
        goal    = env.sample_random_valid(safety)
        current = start.copy()

        for _step in range(80):
            to_goal = goal - current
            dist    = np.linalg.norm(to_goal)
            if dist < step_size:
                break

            # Greedy direction
            direction = to_goal / (dist + 1e-8)

            # Repulsion from nearby obstacles
            repulsion = np.zeros(2)
            for obs in env.obstacles:
                d_surface = obs.distance_to_point(current)
                if d_surface < 15.0:
                    away = current - obs.center
                    away_norm = np.linalg.norm(away) + 1e-8
                    repulsion += (away / away_norm) * (15.0 / (d_surface + 1e-8))

            combined = direction + 0.35 * repulsion
            norm     = np.linalg.norm(combined) + 1e-8
            step_vec = (combined / norm) * step_size
            next_pos = current + step_vec

            if not env.is_valid(next_pos, safety=0.5):
                break

            feat  = extract_features(current, goal, env.obstacles)
            label = step_vec / step_size            # unit-ish direction

            X.append(feat)
            Y.append(label)
            current = next_pos

    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Training routine
# ─────────────────────────────────────────────────────────────────────────────

def train_model(env, epochs: int = 60, batch_size: int = 512,
                n_samples: int = 50_000, save_path: str = "sequential_9.keras"):
    print("[Model] Generating training data …")
    X, Y = generate_training_data(env, n_samples=n_samples)
    print(f"[Model] Dataset size: {len(X):,} samples | feature dim: {X.shape[1]}")

    # Split
    split = int(0.85 * len(X))
    X_train, X_val = X[:split], X[split:]
    Y_train, Y_val = Y[:split], Y[split:]

    model = build_sequential_9()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True,
                                       monitor="val_loss"),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4,
                                          min_lr=1e-6, monitor="val_loss"),
        keras.callbacks.ModelCheckpoint(save_path, save_best_only=True,
                                        monitor="val_loss"),
    ]

    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    print(f"[Model] Saved to {save_path}")
    return model, history
