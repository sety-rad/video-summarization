
"""Load and validate the TVSum50 v1.1 dataset."""

from pathlib import Path

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAT_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "matlab"
    / "matlab"
    / "ydata-tvsum50.mat"
)

VIDEO_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "videos"
    / "video"
)


def read_hdf5_node(h5_file, node):
    """Read HDF5 datasets and MATLAB object references."""

    if isinstance(node, h5py.Reference):
        if not node:
            return None

        return read_hdf5_node(h5_file, h5_file[node])

    if isinstance(node, h5py.Dataset):
        value = node[()]

        if h5py.check_dtype(ref=node.dtype) is not None:
            refs = np.asarray(value).reshape(-1)

            return [
                read_hdf5_node(h5_file, ref)
                for ref in refs
            ]

        return value

    if isinstance(node, h5py.Group):
        return {
            key: read_hdf5_node(h5_file, node[key])
            for key in node.keys()
        }

    return node


def decode_string(value):
    """Decode MATLAB character arrays into Python strings."""

    if value is None:
        return ""

    if isinstance(value, bytes):
        return value.decode("utf-8").strip()

    if isinstance(value, str):
        return value.strip()

    array = np.asarray(value).squeeze()

    if array.dtype.kind in ("U", "S"):
        return "".join(array.astype(str).reshape(-1)).strip()

    if array.dtype.kind in ("u", "i"):
        chars = array.reshape(-1, order="F")

        return "".join(
            chr(int(char))
            for char in chars
            if int(char) != 0
        ).strip()

    return str(value).strip()


def get_field(record, field_name):
    """Retrieve a field from a MATLAB video record."""

    if not isinstance(record, dict):
        raise TypeError(
            f"Expected dictionary, got {type(record)}"
        )

    if field_name not in record:
        raise KeyError(
            f"Field '{field_name}' not found. "
            f"Available fields: {list(record.keys())}"
        )

    return record[field_name]


def load_mat_records():
    """Load all video records from the TVSum MATLAB file."""

    if not MAT_PATH.exists():
        raise FileNotFoundError(
            f"MAT file not found: {MAT_PATH}"
        )

    with h5py.File(MAT_PATH, "r") as h5_file:

        if "tvsum50" not in h5_file:
            raise KeyError(
                f"tvsum50 not found. Available keys: "
                f"{list(h5_file.keys())}"
            )

        raw = read_hdf5_node(
            h5_file,
            h5_file["tvsum50"]
        )

    if isinstance(raw, list):
        records = raw

    elif isinstance(raw, dict):

        fields = list(raw.keys())
        first_field = raw[fields[0]]

        n_records = len(first_field)

        records = []

        for i in range(n_records):

            record = {}

            for field in fields:

                values = raw[field]

                if isinstance(values, list):
                    record[field] = values[i]
                else:
                    record[field] = np.asarray(values)[i]

            records.append(record)

    else:
        raise TypeError(
            f"Unexpected MATLAB structure: {type(raw)}"
        )

    return records


def load_tvsum_dataset():
    """
    Load TVSum50 videos and human annotations.

    Returns:
        list of dictionaries containing:
            video_id
            category
            title
            n_frames
            user_anno
            gt_score
            video_path
    """

    records = load_mat_records()

    dataset = []

    for record in records:

        # MATLAB uses 'video', not 'video_id'.
        video_id = decode_string(
            get_field(record, "video")
        )

        category = decode_string(
            get_field(record, "category")
        )

        title = decode_string(
            get_field(record, "title")
        )

        n_frames = int(
            np.asarray(
                get_field(record, "nframes")
            ).squeeze()
        )

        user_anno = np.asarray(
            get_field(record, "user_anno"),
            dtype=np.float32
        ).squeeze()

        gt_score = np.asarray(
            get_field(record, "gt_score"),
            dtype=np.float32
        ).squeeze().reshape(-1)

        # Ensure shape: (20 annotators, n_frames).
        if user_anno.shape == (n_frames, 20):
            user_anno = user_anno.T

        if user_anno.shape != (20, n_frames):
            raise ValueError(
                f"{video_id}: Invalid annotation shape: "
                f"{user_anno.shape}"
            )

        if gt_score.shape != (n_frames,):
            raise ValueError(
                f"{video_id}: Invalid gt_score shape: "
                f"{gt_score.shape}"
            )

        video_path = VIDEO_DIR / f"{video_id}.mp4"

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        dataset.append({

            "video_id": video_id,
            "category": category,
            "title": title,
            "n_frames": n_frames,
            "user_anno": user_anno,
            "gt_score": gt_score,
            "video_path": video_path

        })

    if len(dataset) != 50:
        raise ValueError(
            f"Expected 50 videos, loaded {len(dataset)}"
        )

    return dataset


if __name__ == "__main__":

    videos = load_tvsum_dataset()

    print("=" * 50)
    print("TVSum50 Dataset Loaded Successfully")
    print("=" * 50)

    print("\nNumber of videos:", len(videos))

    video = videos[0]

    print("\nFirst video information:")

    print("Video ID:", video["video_id"])
    print("Category:", video["category"])
    print("Title:", video["title"])
    print("Number of frames:", video["n_frames"])

    print(
        "Human annotations shape:",
        video["user_anno"].shape
    )

    print(
        "Ground truth score shape:",
        video["gt_score"].shape
    )

    print("Video path:", video["video_path"])

    print("\nDataset validation:")

    print(
        "All videos have 20 annotators:",
        all(v["user_anno"].shape[0] == 20 for v in videos)
    )

    print(
        "All annotation lengths are correct:",
        all(
            v["user_anno"].shape[1] == v["n_frames"]
            for v in videos
        )
    )

    print(
        "All ground-truth lengths are correct:",
        all(
            len(v["gt_score"]) == v["n_frames"]
            for v in videos
        )
    )

    print(
        "All video files exist:",
        all(v["video_path"].exists() for v in videos)
    )

    print("\nDataset loading completed.")

