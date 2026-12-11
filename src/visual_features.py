
"""
Visual feature extraction using pretrained ResNet50.

Measures global visual representativeness using cosine
similarity between frame embeddings and the video centroid.
"""

from pathlib import Path

from PIL import Image
import cv2
import numpy as np
import torch

from torchvision.models import resnet50, ResNet50_Weights


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_resnet50(device=None):

    if device is None:
        device = get_device()

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model = model.to(device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model, weights.transforms()


def extract_video_frames(video_path, n_frames, sample_fps=1.0):

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if n_frames <= 0 or sample_fps <= 0:
        raise ValueError("Invalid frame count or sampling FPS.")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS.")

    step = max(1, round(fps / sample_fps))

    sample_indices = np.arange(
        0,
        n_frames,
        step,
        dtype=np.int64
    )

    frames = []
    frame_indices = []

    try:
        current_index = 0

        while current_index < n_frames:

            success, frame = cap.read()

            if not success:
                break

            if current_index % step == 0:

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                frames.append(frame)
                frame_indices.append(current_index)

            current_index += 1

    finally:
        cap.release()

    frame_indices = np.asarray(frame_indices, dtype=np.int64)

    if len(frame_indices) == 0:
        raise RuntimeError("No frames were decoded.")

    if not np.array_equal(frame_indices, sample_indices[:len(frame_indices)]):
        raise RuntimeError("Sampling indices are inconsistent.")

    return frames, frame_indices, float(fps), n_frames


def extract_embeddings(
    frames,
    model,
    transform,
    device=None,
    batch_size=32
):

    if device is None:
        device = get_device()

    if not frames:
        raise ValueError("No frames provided.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    all_embeddings = []

    with torch.inference_mode():

        for start in range(0, len(frames), batch_size):

            batch_frames = frames[start:start + batch_size]

            tensors = [
                transform(Image.fromarray(frame))
                for frame in batch_frames
            ]

            batch = torch.stack(tensors).to(device)

            features = model(batch)

            all_embeddings.append(features.cpu().numpy())

    return np.concatenate(
        all_embeddings,
        axis=0
    ).astype(np.float32)


def calculate_visual_importance(embeddings):

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("Invalid embeddings.")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    normalized = embeddings / np.maximum(norms, 1e-12)

    centroid = normalized.mean(axis=0)

    centroid_norm = np.linalg.norm(centroid)

    if centroid_norm < 1e-12:
        return np.ones(len(embeddings), dtype=np.float32)

    centroid /= centroid_norm

    raw_scores = normalized @ centroid

    minimum = raw_scores.min()
    maximum = raw_scores.max()

    if maximum - minimum < 1e-12:
        return np.ones(len(raw_scores), dtype=np.float32)

    return (
        (raw_scores - minimum) / (maximum - minimum)
    ).astype(np.float32)


def map_scores_to_frames(sampled_scores, sampled_indices, n_frames):

    sampled_scores = np.asarray(sampled_scores, dtype=np.float32)
    sampled_indices = np.asarray(sampled_indices, dtype=np.int64)

    if len(sampled_scores) != len(sampled_indices):
        raise ValueError("Scores and indices must have equal lengths.")

    if len(sampled_scores) == 0 or n_frames <= 0:
        raise ValueError("Invalid interpolation input.")

    return np.interp(
        np.arange(n_frames),
        sampled_indices,
        sampled_scores
    ).astype(np.float32)


def extract_visual_features(
    video_path,
    n_frames,
    sample_fps=1.0,
    batch_size=32,
    device=None
):

    if device is None:
        device = get_device()

    frames, sampled_indices, fps, n_frames = extract_video_frames(
        video_path,
        n_frames,
        sample_fps
    )

    model, transform = load_resnet50(device)

    embeddings = extract_embeddings(
        frames,
        model,
        transform,
        device,
        batch_size
    )

    sampled_scores = calculate_visual_importance(embeddings)

    frame_scores = map_scores_to_frames(
        sampled_scores,
        sampled_indices,
        n_frames
    )

    return {
        "embeddings": embeddings,
        "sampled_scores": sampled_scores,
        "frame_scores": frame_scores,
        "sampled_indices": sampled_indices,
        "timestamps": sampled_indices / fps,
        "fps": fps,
        "n_frames": n_frames,
        "device": str(device)
    }

