
import csv
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


MAT_FILE = Path("data/raw/matlab/matlab/ydata-tvsum50.mat")
INFO_FILE = Path("data/raw/annotations/data/ydata-tvsum50-info.tsv")


def decode_matlab_text(data):
    return "".join(
        chr(int(value))
        for value in data.flatten(order="F")
        if value != 0
    )


def read_matlab_field(file, tvsum, field, index):
    reference = tvsum[field][index, 0]
    return file[reference][()]


def parse_duration(value):
    minutes, seconds = map(int, value.split(":"))
    return minutes * 60 + seconds


def load_metadata():
    metadata = {}

    with INFO_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            metadata[row["video_id"]] = {
                "duration": parse_duration(row["length"]),
                "category": row["category"],
            }

    return metadata


def get_transition_points(annotation):
    return np.flatnonzero(np.diff(annotation) != 0) + 1


def analyze_video(file, tvsum, index, metadata):
    video_id = decode_matlab_text(
        read_matlab_field(file, tvsum, "video", index)
    )

    category = decode_matlab_text(
        read_matlab_field(file, tvsum, "category", index)
    )

    nframes = int(
        np.asarray(
            read_matlab_field(file, tvsum, "nframes", index)
        ).squeeze()
    )

    duration = metadata[video_id]["duration"]

    annotations = np.asarray(
        read_matlab_field(file, tvsum, "user_anno", index)
    )

    fps = nframes / duration
    expected_two_second_frames = 2 * fps

    all_boundaries = {0, nframes}

    for annotation in annotations:
        transitions = get_transition_points(annotation)
        all_boundaries.update(transitions.tolist())

    sorted_boundaries = sorted(all_boundaries)
    segment_lengths = np.diff(sorted_boundaries)

    boundary_support = Counter()

    for annotation in annotations:
        transitions = get_transition_points(annotation)
        boundary_support.update(transitions.tolist())

    return {
        "video_id": video_id,
        "category": category,
        "nframes": nframes,
        "duration": duration,
        "fps": fps,
        "expected_2s_frames": expected_two_second_frames,
        "n_segments": len(segment_lengths),
        "segment_lengths": segment_lengths,
        "support_distribution": Counter(boundary_support.values()),
    }


def main():
    metadata = load_metadata()

    all_lengths = []

    with h5py.File(MAT_FILE, "r") as file:
        tvsum = file["tvsum50"]
        number_of_videos = tvsum["video"].shape[0]

        print("Number of videos:", number_of_videos)

        for index in range(number_of_videos):
            result = analyze_video(file, tvsum, index, metadata)

            lengths = result["segment_lengths"]
            all_lengths.extend(lengths.tolist())

            if index < 5:
                print("\n" + "=" * 60)
                print("Video:", result["video_id"])
                print("Category:", result["category"])
                print("Frames:", result["nframes"])
                print("Duration:", result["duration"], "seconds")
                print("Estimated FPS:", round(result["fps"], 2))
                print(
                    "Expected frames in 2 seconds:",
                    round(result["expected_2s_frames"], 2),
                )
                print("Reconstructed intervals:", result["n_segments"])

                print(
                    "Interval length statistics:",
                    "min =", int(lengths.min()),
                    "| median =", round(float(np.median(lengths)), 2),
                    "| mean =", round(float(np.mean(lengths)), 2),
                    "| max =", int(lengths.max()),
                )

                print(
                    "10 most common interval lengths:",
                    Counter(lengths.tolist()).most_common(10),
                )

                print(
                    "Boundary support:",
                    dict(sorted(result["support_distribution"].items())),
                )

    all_lengths = np.asarray(all_lengths)

    print("\n" + "=" * 60)
    print("GLOBAL INTERVAL STATISTICS")
    print("=" * 60)

    print("Total reconstructed intervals:", len(all_lengths))
    print("Minimum length:", int(all_lengths.min()))
    print("Median length:", round(float(np.median(all_lengths)), 2))
    print("Mean length:", round(float(np.mean(all_lengths)), 2))
    print("Maximum length:", int(all_lengths.max()))

    print(
        "10 most common interval lengths:",
        Counter(all_lengths.tolist()).most_common(10),
    )

    print("\nInspection finished.")


if __name__ == "__main__":
    main()
