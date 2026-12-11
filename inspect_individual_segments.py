
import h5py
import numpy as np
from pathlib import Path
from collections import Counter


MAT_FILE = Path("data/raw/matlab/matlab/ydata-tvsum50.mat")


def decode_matlab_text(data):
    return "".join(
        chr(int(value))
        for value in data.flatten(order="F")
        if value != 0
    )


def read_field(file, tvsum, field, index):
    reference = tvsum[field][index, 0]
    return file[reference][()]


def get_run_lengths(annotation):
    """
    Return lengths of consecutive regions with identical scores.
    """
    boundaries = np.flatnonzero(np.diff(annotation) != 0) + 1
    boundaries = np.concatenate(([0], boundaries, [len(annotation)]))
    return np.diff(boundaries)


def main():
    with h5py.File(MAT_FILE, "r") as file:
        tvsum = file["tvsum50"]

        for video_index in range(5):
            video_id = decode_matlab_text(
                read_field(file, tvsum, "video", video_index)
            )

            annotations = np.asarray(
                read_field(file, tvsum, "user_anno", video_index)
            )

            print("\n" + "=" * 65)
            print("VIDEO:", video_id)
            print("Number of annotators:", annotations.shape[0])
            print("Number of frames:", annotations.shape[1])

            all_lengths = []

            for annotator_index, annotation in enumerate(annotations):
                lengths = get_run_lengths(annotation)
                all_lengths.extend(lengths.tolist())

                if annotator_index < 3:
                    print(f"\nAnnotator {annotator_index + 1}:")
                    print("Number of runs:", len(lengths))
                    print(
                        "Most common lengths:",
                        Counter(lengths.tolist()).most_common(8),
                    )

            print("\nCombined statistics for this video:")
            print("Total runs:", len(all_lengths))
            print(
                "Most common lengths:",
                Counter(all_lengths).most_common(10),
            )

    print("\nInspection finished.")


if __name__ == "__main__":
    main()
