# Video Summarization Using Visual and Temporal Features

> **Warning (audit, Dec 2026):** the results below were produced with a custom protocol under which a *random-score* baseline reaches F1 = 0.345, above all three methods. They should not be read as evidence of agreement with human annotations. See [AUDIT.md](AUDIT.md). These numbers are kept for the record only.


An experimental study of unsupervised video summarization using visual representativeness and temporal information on the TVSum50 dataset.

## Overview

Video summarization aims to produce a concise representation of a video by selecting its most informative segments while preserving important content.

This project investigates how visual and temporal features contribute to unsupervised video summarization. Three approaches are implemented and evaluated under the same segmentation strategy, summary-length constraint, and evaluation protocol.

The project focuses on comparing:

- **Visual-based summarization:** Identifying visually representative frames using pretrained CNN features.
- **Temporal-based summarization:** Measuring visual changes between sampled frames to identify temporal variations.
- **Combined visual-temporal summarization:** Integrating both feature types to estimate frame importance.

The experiments are conducted on all 50 videos of the TVSum50 dataset, using a 15% summary budget.

## Research Questions

The project investigates the following questions:

1. How effectively can visual representativeness identify important video segments?
2. How useful are temporal changes for identifying informative segments?
3. Does combining visual and temporal features improve summarization performance compared with using either feature independently?
4. Does the effectiveness of these approaches vary across different video categories?

## Dataset

**TVSum50** is a benchmark dataset for video summarization introduced by Song et al. (2015).

- 50 YouTube videos.
- 10 video categories, with 5 videos per category.
- 20 human annotators per video.
- Human importance ratings on a scale from 1 to 5.
- Segment-level annotations represented as frame-level importance scores in the MATLAB dataset.

The dataset includes videos from different domains, including vehicle-related activities, animal grooming, demonstrations, and public events.

### Categories

| Code | Category |
|---|---|
| VT | Changing Vehicle Tire |
| VU | Getting Vehicle Unstuck |
| GA | Grooming an Animal |
| MS | Making Sandwich |
| PK | Parkour |
| PR | Parade |
| FM | Flash Mob Gathering |
| BK | Bee-Keeping |
| BT | Attempting Bike Tricks |
| DS | Dog Show |

**Dataset source:** [TVSum50 Official Repository](https://github.com/yalesong/tvsum)

The dataset is not included in this repository. Users must obtain the dataset separately and organize the files according to the project structure.

## Methodology

The system implements three independent importance-scoring approaches. All methods use the same video sampling positions, temporal segmentation, Knapsack optimization, and summary budget.

### 1. Visual-Based Summarization

Visual features are extracted using a pretrained ResNet50 model with ImageNet weights.

The final fully connected classification layer is replaced with an identity layer to obtain 2048-dimensional frame embeddings.

The visual importance of each sampled frame is calculated using the cosine similarity between its normalized embedding and the normalized global video embedding centroid.

Let \(e_i\) denote the embedding of frame \(i\). The normalized embedding is:

\[
\hat e_i=\frac{e_i}{\|e_i\|_2}
\]

The video centroid is calculated as:

\[
c=\frac{1}{N}\sum_{i=1}^{N}\hat e_i
\]

After normalizing the centroid, visual importance is calculated as:

\[
S_v(i)=\hat e_i^\top \hat c
\]

The resulting scores are normalized using Min-Max normalization and interpolated to obtain frame-level importance scores.

This approach favors frames that are visually representative of the overall video content.

### 2. Temporal-Based Summarization

Temporal importance is estimated using Mean Absolute Frame Difference (MAFD).

For each sampled frame:

1. Resize the frame to 224 × 224 pixels.
2. Convert the RGB image to grayscale.
3. Normalize pixel intensities to the range [0, 1].
4. Calculate the mean absolute difference from the previous sampled frame.

The temporal difference is:

\[
D_t=\frac{1}{WH}
\sum_{x=1}^{W}\sum_{y=1}^{H}
|I_t(x,y)-I_{t-1}(x,y)|
\]

where \(I_t\) represents the grayscale image at sampled time \(t\).

The resulting scores are normalized using Min-Max normalization and interpolated to obtain frame-level temporal importance scores.

Higher scores indicate larger visual changes between consecutive sampled frames.

### 3. Combined Visual-Temporal Summarization

The combined method integrates normalized visual and temporal importance scores using a weighted linear combination.

\[
S_c(i)=\alpha S_v(i)+(1-\alpha)S_t(i)
\]

where:

- \(S_v(i)\): Visual importance score.
- \(S_t(i)\): Temporal importance score.
- \(\alpha\): Visual feature weight.

The experimental configuration uses:

\[
\alpha=0.5
\]

Therefore:

\[
S_c(i)=0.5S_v(i)+0.5S_t(i)
\]

Both feature streams contribute equally to the final importance score.

## Temporal Segmentation

Videos are divided into temporal segments before summary generation.

The segmentation strategy uses:

- Base segment length: 50 frames.
- Random boundary perturbation: -14 to +15 frames.
- Global random seed: 42.
- Video-specific deterministic seeds.

The segmentation uses zero-based, half-open intervals:

\[
[start,end)
\]

All three summarization methods share exactly the same segment boundaries for each video.

This ensures that the comparison focuses on the importance-scoring methods rather than differences in segmentation.

## Summary Generation

Summary generation is formulated as a 0/1 Knapsack optimization problem.

For each segment:

- Weight: Number of frames in the segment.
- Value: Mean frame importance score within that segment.
- Capacity: Maximum allowed summary length.

A Dynamic Programming implementation selects the segments that maximize total importance without exceeding the summary budget.

The selected segments are converted into binary frame-level summaries:

- `1`: Frame included in the summary.
- `0`: Frame excluded from the summary.

The summary budget is:

\[
B=\lfloor 0.15N\rfloor
\]

where \(N\) is the total number of video frames.

All three methods use the same 15% budget and Knapsack implementation.

Because segments are selected as indivisible units, the actual number of selected frames can be smaller than the maximum budget.

## Experimental Configuration

| Parameter | Value |
|---|---|
| Dataset | TVSum50 v1.1 |
| Number of videos | 50 |
| Sampling frequency | 1 FPS |
| Visual feature extractor | ResNet50 |
| Pretrained weights | ImageNet |
| Embedding dimension | 2048 |
| Image input size | 224 × 224 |
| Batch size | 32 |
| Temporal feature | Mean Absolute Frame Difference |
| Visual weight | 0.5 |
| Temporal weight | 0.5 |
| Summary budget | 15% |
| Base segment length | 50 frames |
| Random seed | 42 |
| Pipeline version | 2.0 |
| Frame count reference | TVSum metadata |

The number of frames specified in the TVSum metadata is used as the reference frame count to maintain consistency between video processing and human annotations.

## Evaluation Protocol

Each generated summary is compared against 20 human reference summaries for the corresponding video.

Human reference summaries are generated by applying the same temporal segmentation and Knapsack optimization procedure to each annotator's importance scores.

The evaluation calculates:

- **Precision:** Proportion of selected frames that also appear in the human reference summary.
- **Recall:** Proportion of human-reference frames recovered by the generated summary.
- **F1-score:** Harmonic mean of Precision and Recall.

\[
F1=\frac{2PR}{P+R}
\]

For each video and method, the metrics are averaged across the 20 annotators.

Overall results are calculated by averaging the per-video metrics across all 50 videos.

Category-level results are calculated by averaging the per-video metrics within each category.

The evaluation produces 3,000 method-to-annotator comparisons:

\[
50\times3\times20=3000
\]

## Experimental Results

### Overall Performance

The following results are obtained from the completed experiments on all 50 TVSum videos.

| Method | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Visual | 0.2958 | 0.2960 | 0.2959 |
| Temporal | 0.2930 | 0.2932 | 0.2931 |
| **Combined** | **0.3192** | **0.3194** | **0.3193** |

The combined approach achieves the highest mean F1-score among the three evaluated methods.

Its relative F1 improvement is approximately:

- 7.90% compared with Visual.
- 8.92% compared with Temporal.

These results indicate that combining visual representativeness and temporal information improved average agreement with the generated human reference summaries in this experiment.

### Per-Video Comparison

The combined method achieves a higher F1-score than:

- Visual in 36 out of 50 videos.
- Temporal in 35 out of 50 videos.

However, its performance is not consistently better for every individual video.

### Category-Level Analysis

The best-performing method differs across categories.

| Category | Best Method | F1-score |
|---|---|---:|
| BK | Temporal | 0.3306 |
| BT | Temporal | 0.3672 |
| DS | Combined | 0.3131 |
| FM | Visual | 0.3910 |
| GA | Combined | 0.3142 |
| MS | Combined | 0.2789 |
| PK | Combined | 0.3558 |
| PR | Combined | 0.3607 |
| VT | Combined | 0.3177 |
| VU | Combined | 0.3338 |

The results suggest that the relative contribution of visual and temporal information varies depending on video content.

### Result Files

The experiment generates the following CSV files:

| File | Description |
|---|---|
| `overall_results.csv` | Overall performance across 50 videos |
| `per_video_results.csv` | Individual video performance |
| `per_annotator_results.csv` | Results for individual human annotators |
| `category_results.csv` | Performance across the 10 categories |

## Visualizations

The following figures provide different perspectives on the experimental results.

### Overall F1 Comparison

![Overall F1 Comparison](results/figures/overall_f1.png)

### Category-Level F1 Comparison

![Category F1 Comparison](results/figures/category_f1.png)

### Per-Video F1 Comparison

![Per-Video F1 Comparison](results/figures/per_video_f1.png)

### Paired F1 Differences

![F1 Differences](results/figures/f1_differences.png)

## Project Structure

```text
video-summarization/
│
├── data/
│   ├── raw/
│   │   ├── matlab/
│   │   │   └── matlab/
│   │   │       └── ydata-tvsum50.mat
│   │   └── videos/
│   │       └── video/
│   │           └── *.mp4
│   │
│   └── processed/
│       └── summaries/
│           └── *.npz
│
├── src/
│   ├── data_loader.py
│   ├── feature_extraction.py
│   ├── visual_features.py
│   ├── temporal_features.py
│   ├── segmentation.py
│   ├── knapsack.py
│   └── summary_generation.py
│
├── experiments/
│   ├── run_experiments.py
│   ├── evaluation.py
│   └── visualize_results.py
│
├── results/
│   ├── overall_results.csv
│   ├── per_video_results.csv
│   ├── per_annotator_results.csv
│   ├── category_results.csv
│   └── figures/
│
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

git clone https://github.com/sety-rad/video-summarization.git
cd video-summarization

# Install dependencies
pip install -r requirements.txt

### 2. Install Dependencies

The project requires Python and the following libraries:

```bash
pip install numpy opencv-python pillow torch torchvision h5py pandas matplotlib
```

For GPU acceleration, install the PyTorch and Torchvision versions compatible with your CUDA environment.

### 3. Prepare the Dataset

Download TVSum50 from the [official repository](https://github.com/yalesong/tvsum).

Extract the MATLAB annotation file to:

```text
data/raw/matlab/matlab/ydata-tvsum50.mat
```

Place the 50 video files in:

```text
data/raw/videos/video/
```

The video filenames must match the video identifiers in the TVSum metadata.

### 4. Run the Experiments

From the project root:

```bash
python -m experiments.run_experiments
```

The generated feature scores, summaries, segmentation boundaries, and experiment configuration are saved as compressed `.npz` files in:

```text
data/processed/summaries/
```

### 5. Evaluate the Results

```bash
python -m experiments.evaluation
```

The evaluation generates four CSV result files in:

```text
results/
```

### 6. Generate Visualizations

```bash
python -m experiments.visualize_results
```

The figures are saved in:

```text
results/figures/
```

## Limitations

Several limitations should be considered when interpreting the results.

1. **Global visual representation:** The visual method uses similarity to a global video centroid. It may favor frequently occurring visual content and does not explicitly model scene diversity or semantic importance.

2. **Simple temporal representation:** Mean Absolute Frame Difference captures pixel-level visual changes but does not distinguish meaningful events from camera movement, illumination changes, or other irrelevant variations.

3. **Fixed feature weights:** The combined approach uses equal weights (0.5 and 0.5). Other weight configurations have not been systematically evaluated.

4. **Fixed segmentation strategy:** All approaches use the same perturbed 50-frame segmentation. Important events may not align with these segment boundaries.

5. **Segment-level selection:** The Knapsack algorithm selects complete segments, which can result in summaries shorter than the maximum allowed budget.

6. **Evaluation limitations:** The reported F1-scores measure agreement with algorithmically generated human reference summaries. No statistical significance testing or independent user study is included.

7. **Category dependence:** The best-performing approach varies across categories, suggesting that no single feature type is uniformly optimal.

## Future Work

Potential extensions include:

- Investigating different visual-temporal weighting strategies.
- Exploring semantic visual representations.
- Evaluating additional temporal features.
- Incorporating scene diversity and redundancy reduction.
- Testing alternative segmentation strategies.
- Conducting statistical significance analysis.
- Comparing results with additional video summarization benchmarks.

## References

1. Song, Y., Vallmitjana, J., Stent, A., & Jaimes, A. (2015). *TVSum: Summarizing Web Videos Using Titles.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 5179–5187.  
   https://doi.org/10.1109/CVPR.2015.7299154

2. TVSum50 Dataset and Reference Implementation.  
   https://github.com/yalesong/tvsum

3. Torchvision ResNet50 Documentation.  
   https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html

---

**Note:** This project is an independent experimental implementation for studying visual and temporal features in unsupervised video summarization. It is not intended to reproduce a specific published model.