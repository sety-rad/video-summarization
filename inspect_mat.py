import h5py
import numpy as np

mat_path = "data/raw/matlab/matlab/ydata-tvsum50.mat"

with h5py.File(mat_path, "r") as f:
    tvsum = f["tvsum50"]

    fields = [
        "video", "category", "title",
        "length", "nframes", "user_anno", "gt_score"
    ]

    print("Number of videos:", tvsum["video"].shape)

    for i in range(3):
        print(f"\n{'=' * 50}")
        print(f"VIDEO INDEX: {i}")
        print("=" * 50)

        for field in fields:
            ref = tvsum[field][i, 0]
            obj = f[ref]
            data = obj[()]

            print(f"\n{field}:")
            print("Shape:", data.shape)
            print("Dtype:", data.dtype)

            if field in ["video", "category", "title", "length"]:
                if data.dtype == np.uint16:
                    value = "".join(
                        chr(int(x))
                        for x in data.flatten(order="F")
                        if x != 0
                    )
                    print("Value:", value)
                else:
                    print("Value:", data)

            elif field == "nframes":
                print("Value:", data)

