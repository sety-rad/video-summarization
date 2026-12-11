# Video Summarization Using Visual and Temporal Features

An experimental study of unsupervised video summarization using pretrained visual representations and temporal motion cues on the **TVSum50** dataset.

## Overview

Video summarization aims to produce a concise representation of a video by selecting informative segments while preserving important content.

This project investigates the contributions of visual and temporal features to video summarization under a strict **15% summary-length budget**. Three approaches are implemented and experimentally compared under identical evaluation protocols and budget constraints:

- **Visual-based summarization:** Measures global visual novelty using frame embeddings extracted from an ImageNet-pretrained ResNet50.
- **Temporal-based summarization:** Measures changes between consecutive frames using Mean Absolute Frame Difference (MAFD), with logarithmic compression and temporal smoothing.
- **Combined visual-temporal summarization:** Integrates rank-normalized visual and temporal scores using equal-weight fusion and category-stratified 5-fold cross-validation.

All experiments are conducted on all 50 videos of TVSum50.

The feature extraction methods are unsupervised. However, the cross-validation fusion configuration uses human annotations on training videos to select the fusion weight. Therefore, the complete framework is more accurately described as **unsupervised feature extraction with validation-based fusion-weight selection**.

## Research Questions

This study addresses the following research questions:

1. How effectively can pretrained visual embeddings identify informative video segments, and how does visual novelty compare with centroid similarity?
2. How useful are temporal frame differences for identifying informative segments when combined with logarithmic compression and temporal smoothing?
3. Does combining visual and temporal features improve summarization performance compared with using either feature independently?
4. How does the choice of segment-value formulation (mean versus total importance) in 0/1 Knapsack affect segment selection and summary quality?

## Dataset

### TVSum50

**TVSum50** is a benchmark dataset for video summarization introduced by Song et al. (2015).

Dataset characteristics:

- 50 YouTube videos.
- 10 semantic categories, with 5 videos per category.
- 20 human annotators per video.
- Human importance ratings on a scale from 1 to 5.
- Annotations correspond to approximately 2-second video shots and are represented as frame-level importance scores in the MATLAB annotation file.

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

The dataset is not included in this repository. Users must obtain it separately and organize the files according to the project structure described below.

## Methodology

All three approaches operate on frames sampled at 1 FPS. Sampled importance scores are subsequently interpolated to the original video frame resolution before summary generation.

### 1. Visual-Based Summarization

Visual features are extracted using an ImageNet-pretrained ResNet50 backbone. The final classification layer is replaced with an identity mapping to obtain 2048-dimensional frame embeddings.

Let $e_i$ represent the embedding of sampled frame $i$. Each embedding is L2-normalized:

$$\hat{e}_i = \frac{e_i}{\Vert e_i \Vert_2}$$

The normalized video centroid is calculated as:

$$c = \frac{1}{N}\sum_{i=1}^{N}\hat{e}_i, \qquad \hat{c} = \frac{c}{\Vert c \Vert_2}$$

Visual novelty is defined as the complement of cosine similarity between each frame embedding and the video centroid:

$$S_v^{\text{raw}}(i) = 1 - \hat{e}_i^\top \hat{c}$$

Higher scores indicate frames that are visually different from the overall appearance of the video.

The resulting novelty scores are:

1. Smoothed using a 1D Gaussian filter with $\sigma = 2.0$ sampled frames.
2. Normalized using percentile-rank normalization to obtain scores in $[0, 1]$.
3. Interpolated to the original frame resolution.

This approach investigates whether visually distinctive moments provide useful information for video summarization.

### 2. Temporal-Based Summarization

Temporal importance is estimated using Mean Absolute Frame Difference (MAFD) between consecutive sampled frames. Frames are converted to grayscale, resized to $224 \times 224$, and scaled to $[0, 1]$.

The difference between consecutive frames is calculated as:

$$D_t = \frac{1}{WH} \sum_{x=1}^{W}\sum_{y=1}^{H} \vert I_t(x,y) - I_{t-1}(x,y)\vert$$

Raw frame differences can contain extreme spikes around abrupt shot transitions, which compress ordinary motion variations under conventional min-max normalization. To address this issue, the following transformations are applied:

1. **Logarithmic compression:**

$$D'_t = \log(1 + 10 D_t)$$

2. **Temporal smoothing:** A 1D Gaussian filter with $\sigma = 2.0$ sampled frames is applied.

3. **Rank normalization:**

$$S_t(i) = \mathrm{RankNorm}\left(G_{\sigma=2.0} * D'_i\right)$$

The resulting temporal importance scores are interpolated to the original video frame resolution.

### 3. Combined Visual-Temporal Summarization

Visual and temporal scores are independently rank-normalized before fusion. The combined importance score is calculated as:

$$S_c(i) = \alpha S_t(i) + (1 - \alpha) S_v(i)$$

where $S_t(i)$ is the temporal importance score, $S_v(i)$ is the visual novelty score, and $\alpha \in [0, 1]$ is the temporal contribution weight.

Two fusion configurations are investigated:

- **Equal-weight fusion:** $\alpha = 0.5$, where both feature streams contribute equally.
- **Category-stratified 5-fold cross-validation:** TVSum50 is divided into five disjoint folds, each containing 10 videos (one video from each of the 10 categories). For each fold:
  - 40 videos are used for fusion-weight selection.
  - 10 videos are held out for evaluation.
  - The temporal weight is selected from $\alpha \in \{0.0, 0.1, 0.2, \ldots, 1.0\}$ by maximizing mean F1-score on the 40 training videos, then applied to the 10 held-out videos.
  - Human annotations from the held-out videos are not used to select their fusion weights.

## Summary Generation

Summary generation is formulated as a 0/1 Knapsack optimization problem with a maximum summary budget of:

$$B = \lfloor 0.15 N \rfloor$$

where $N$ is the total number of video frames. Each candidate temporal segment $k$ has weight equal to its duration in frames:

$$w_k = \text{end}_k - \text{start}_k$$

Two segment-value formulations are investigated:

- **Standard Mean-Value Knapsack:**

$$v_k^{\text{mean}} = \frac{1}{\vert S_k \vert} \sum_{t \in S_k} s_t$$

  This formulation follows the segment-mean objective used in the reference TVSum MATLAB evaluation script.

- **Modified Total-Importance (Sum-Value) Knapsack:**

$$v_k^{\text{sum}} = \sum_{t \in S_k} (s_t - s_{\min} + \epsilon)$$

  where $\epsilon = 10^{-6}$ ensures positive segment values. Unlike the mean-value formulation, this objective accounts for the accumulated importance across the entire segment.

**Important:** Mean-value Knapsack is used for the primary comparison of the three summarization approaches. Modified Total-Importance Knapsack is reported separately as a supplementary decoder ablation rather than being mixed into the primary comparison. Because complete segments are selected, the actual summary length can be slightly lower than the 15% maximum budget.

## Evaluation Protocol

All approaches are evaluated using frame-level Precision, Recall, and F1-score against 20 human-generated reference summaries per video under two evaluation protocols.

### 1. Official-Protocol Implementation

The first protocol follows the segmentation and reference-generation logic of `script_evaluate_result.m` and `solve_knapsack.m` from the official TVSum repository:

- Human reference summaries are generated using fixed 60-frame segments.
- Predicted summaries use an independent ~50-frame segmentation with randomized boundary jitter.
- Both reference and predicted summaries use a 15% budget and mean-value Knapsack.

This is an independent implementation of the official reference-generation and segmentation logic paired with this project's feature extraction and experimental methods; it should not be interpreted as a reproduction of every original TVSum baseline.

### 2. Two-Second Grid Protocol

The second protocol uses fixed temporal segments matching the dataset's native annotation granularity:

$$L_{\text{segment}} = \mathrm{round}(2 \times \mathrm{FPS})$$

Segmentation is derived solely from video metadata rather than prediction scores, and both human reference summaries and predicted summaries share this fixed grid.

### Evaluation Metrics and Reference Baselines

- **Frame-level F1-score:**

$$P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F1 = \frac{2PR}{P + R}$$

  Calculated against each of the 20 human annotators and averaged per video, then across all 50 videos.

- **Spearman Rank Correlation ($\rho$) and Kendall's Tau ($\tau$):** Measure monotonic and rank agreement between frame-level predicted importance scores and mean human importance annotations.
- **95% Bootstrap Confidence Intervals:** Computed using 10,000 bootstrap resamples of the 50 per-video F1-scores.
- **Paired Wilcoxon Signed-Rank Test:** Tests whether per-video F1-score differences between each method and the Random baseline are statistically significant.
- **Random Baseline:** Evaluated across 5 random seeds.
- **Human Leave-One-Out (LOO) Pairwise Agreement:** For each video, each annotator's Knapsack summary is evaluated pairwise against the summaries of the remaining 19 annotators and averaged across all 20 annotators. Placing human agreement on the same pairwise F1 scale as model predictions provides a realistic inter-annotator reference ceiling rather than an achievable algorithmic guarantee.

## Experimental Configuration

| Parameter | Configuration |
|---|---|
| Dataset | TVSum50 v1.1 |
| Number of videos | 50 (10 categories, 5 per category) |
| Human annotators per video | 20 |
| Frame sampling frequency | 1 FPS |
| Visual backbone | ResNet50 (ImageNet pretrained, 2048-D) |
| Temporal feature | Mean Absolute Frame Difference ($224 \times 224$ grayscale) |
| Gaussian smoothing | $\sigma = 2.0$ sampled frames |
| Logarithmic compression scale | 10 |
| Summary budget | Maximum 15% |
| Primary Knapsack objective | Segment mean |
| Supplementary Knapsack objective | Modified total segment importance (shifted sum) |
| Cross-validation | 5-fold category-stratified (40 train / 10 test) |
| Fusion weight candidates | $\alpha \in \{0.0, 0.1, \ldots, 1.0\}$ |
| Bootstrap resamples | 10,000 |
| Random baseline seeds | 5 |
| Random seed | 42 |

## Experimental Results

All reported results correspond to experiments on all 50 TVSum videos under a 15% maximum summary budget.

### 1. Official-Protocol Evaluation

*50 videos | 15% maximum summary budget | Mean-value Knapsack for primary methods*

| Method | Mean F1 | 95% Bootstrap CI | Wilcoxon $p$ (vs. Random) |
|---|---:|---:|---:|
| *Human LOO Pairwise Agreement* | *0.2505* | *[0.2375, 0.2640]* | *<0.0001* |
| Combined (5-fold CV fusion) | **0.1855** | [0.1684, 0.2038] | 0.0001 |
| Temporal (`log1p` + smoothing) | **0.1846** | [0.1680, 0.2025] | 0.0002 |
| Visual (novelty + smoothing) | **0.1696** | [0.1521, 0.1874] | 0.0390 |
| *Random Baseline* | *0.1478* | *[0.1432, 0.1522]* | *1.0000* |

**Supplementary Knapsack Decoder Ablation (Official Segmentation with Modified Objective):**

| Method | Mean F1 | 95% Bootstrap CI | Wilcoxon $p$ (vs. Random) |
|---|---:|---:|---:|
| Temporal (`log1p` + smoothing, Modified Sum-Value Knapsack) | **0.1936** | [0.1714, 0.2181] | 0.0002 |

This result is reported separately because it uses the official segmentation boundaries with a modified segment-value objective rather than the standard mean-value objective.

### 2. Two-Second Grid Evaluation

*50 videos | 15% maximum summary budget | Mean-value Knapsack*

| Method | Mean F1 | 95% Bootstrap CI | Wilcoxon $p$ (vs. Random) |
|---|---:|---:|---:|
| *Human LOO Pairwise Agreement* | *0.2537* | *[0.2408, 0.2675]* | *<0.0001* |
| Combined (Equal-weight fusion) | **0.2012** | [0.1766, 0.2279] | 0.0003 |
| Combined (5-fold CV fusion) | **0.1998** | [0.1750, 0.2263] | 0.0003 |
| Temporal (`log1p` + smoothing) | **0.1968** | [0.1720, 0.2254] | 0.0006 |
| Visual (novelty + smoothing) | **0.1834** | [0.1596, 0.2090] | 0.0329 |
| *Random Baseline* | *0.1500* | *[0.1446, 0.1558]* | *1.0000* |

### 3. Feature Ablation and Frame-Level Correlation

Frame-level correlation with mean human annotations and resulting summary F1-scores (Mean-value Knapsack):

| Feature Variant | Spearman $\rho$ | Kendall $\tau$ | Official F1 | Grid F1 |
|---|---:|---:|---:|---:|
| Visual — Centroid Similarity | -0.0813 | -0.0518 | 0.1257 | 0.1229 |
| Visual — Global Novelty (unsmoothed) | +0.0813 | +0.0518 | 0.1720 | 0.1828 |
| Visual — Global Novelty + Smoothing + Rank | +0.0706 | +0.0449 | 0.1696 | 0.1834 |
| Temporal — Raw MAFD | +0.2086 | +0.1419 | 0.1698 | 0.1761 |
| Temporal — `log1p` + Smoothing + Rank | **+0.2578** | **+0.1779** | **0.1846** | **0.1968** |

### 4. Key Findings

- **Temporal features provide the strongest individual signal.** Temporal importance achieves substantially higher rank correlation with human annotations ($\rho = 0.2578$) than visual novelty, indicating that consecutive-frame motion changes carry stronger alignment with human importance judgments on TVSum50.
- **Visual novelty outperforms centroid similarity.** The negative rank correlation of centroid similarity ($\rho = -0.0813$) shows that favoring visually average frames does not align with human ratings. Using its complement as a novelty score reverses the correlation and raises F1 above random under both protocols.
- **Feature fusion depends on protocol and segmentation alignment.** Under the two-second grid protocol, both equal-weight (`0.2012`) and 5-fold CV fusion (`0.1998`) achieve higher mean F1-scores than either individual modality. Under the official-protocol implementation, 5-fold CV fusion (`0.1855`) is only marginally higher than Temporal with Mean Knapsack (`0.1846`) and selects temporal-dominant weights ($\alpha \in \{0.7, 0.8\}$).
- **Temporal preprocessing improves motion scoring.** Logarithmic compression, 2-second Gaussian smoothing, and rank normalization consistently improve temporal performance over raw MAFD.
- **Knapsack objective affects segment-length selection.** Under variable-length prediction segments (`official`, candidate mean `50.19` frames), Mean Knapsack systematically selects shorter segments (mean `39.86` frames), whereas Modified Sum-Value Knapsack restores natural segment lengths (mean `50.40` frames, $p < 0.0001$) while strictly respecting the 15% budget (`max_actual_ratio <= 0.1500`). For the improved temporal score, Mean Knapsack achieves `0.1846` while Modified Sum-Value Knapsack achieves `0.1936`.
- **A gap remains relative to human agreement.** Although all proposed methods significantly outperform the random baseline, performance remains below the Human LOO Pairwise Agreement (`0.2505`–`0.2537`).

### Statistical Interpretation

The reported Wilcoxon tests compare each individual method against the Random baseline. Statistical significance against a random baseline does not establish that one proposed method is significantly better than another. In particular, small differences between Combined and Temporal should not be interpreted as statistically significant without a dedicated paired comparison, and confidence intervals and per-video variability should be taken into account. Reported Wilcoxon p-values are unadjusted for multiple comparisons across methods and protocols.

## Visualizations

### Experimental Comparison

![Experimental Comparison](results/recovery/recovery_comparison.png)

The figure above compares baseline and proposed feature configurations across both evaluation protocols (left) alongside frame-level rank correlations with mean human annotations (right). Additional CSV outputs—including per-video results, frame-level correlations, Knapsack length/budget audits, and cross-validation fusion weights—are saved under `results/recovery/`.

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
│   ├── improved_scoring.py
│   ├── segmentation.py
│   ├── knapsack.py
│   ├── summary_generation.py
│   └── tvsum_protocol.py
│
├── experiments/
│   ├── run_experiments.py
│   ├── evaluate_protocols.py
│   ├── run_recovery_experiments.py
│   ├── audit_knapsack_behavior.py
│   ├── protocol_audit.py
│   └── plot_recovery_results.py
│
├── tests/
│   ├── __init__.py
│   └── test_recovery.py
│
├── results/
│   ├── protocols/
│   └── recovery/
│
├── requirements.txt
└── README.md

```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone [https://github.com/sety-rad/video-summarization.git](https://github.com/sety-rad/video-summarization.git)
cd video-summarization

```

### 2. Install Dependencies

```bash
pip install -r requirements.txt

```

A Python 3 environment (ideally a dedicated virtual environment) is recommended.

### 3. Prepare the Dataset

Download TVSum50 from the [official repository](https://github.com/yalesong/tvsum) and place the files in:

* MATLAB annotation file: `data/raw/matlab/matlab/ydata-tvsum50.mat`
* Video files: `data/raw/videos/video/*.mp4`

### 4. Extract Features

For initial feature extraction and generation of processed score files:

```bash
python -m experiments.run_experiments

```

This generates processed feature score files under `data/processed/summaries/`.

### 5. Run Unit Tests

```bash
python -m unittest tests.test_recovery -v

```

### 6. Run Main Experiments

```bash
python -m experiments.run_recovery_experiments

```

Evaluates feature variants, fusion configurations, the Human LOO Pairwise Agreement reference, and the Random baseline under both evaluation protocols.

### 7. Run Knapsack Analysis

```bash
python -m experiments.audit_knapsack_behavior

```

Measures actual summary-length ratios, budget utilization, number of selected segments, and selected segment length distributions for Mean versus Modified Sum-Value Knapsack.

### 8. Generate Experimental Figures

```bash
python -m experiments.plot_recovery_results

```

*Note:* Step 4 requires the raw video files and pretrained ResNet50 weights. Steps 6–8 operate directly on the saved processed score files.

## Limitations

1. **Pretrained Visual Representations:** ImageNet-pretrained ResNet50 embeddings capture visual appearance rather than high-level semantic events, and global novelty can also assign high scores to unusual or irrelevant frames.
2. **Temporal Feature Limitations:** MAFD measures pixel-level changes rather than semantic motion; camera movement, illumination shifts, and abrupt cuts can elevate scores independently of event importance.
3. **Sampling Frequency:** Sampling at 1 FPS limits the ability to capture rapid or sub-second motion patterns.
4. **Segmentation Sensitivity:** Evaluation results depend on segmentation boundaries and the chosen Knapsack objective.
5. **Fusion Validation:** Cross-validation fusion selects weights using human annotations on training folds, so the combined pipeline is not entirely annotation-independent.
6. **Benchmark Scope:** Experiments are limited to TVSum50; generalization to other benchmarks (e.g., SumMe) remains untested.
7. **Human Agreement Gap:** All evaluated methods remain below the Human LOO Pairwise Agreement, indicating that current features do not fully capture human importance judgments.

## Future Work

* Evaluating vision-language representations (e.g., CLIP) for semantic visual novelty.
* Incorporating optical flow or higher-FPS temporal features to separate camera motion from foreground activity.
* Exploring diversity-aware and redundancy-aware summary generation.
* Evaluating the framework on additional benchmarks such as SumMe.
* Conducting paired statistical tests across candidate methods alongside baseline comparisons.

## References

1. Song, Y., Vallmitjana, J., Stent, A., & Jaimes, A. (2015). *TVSum: Summarizing Web Videos Using Titles.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 5179–5187. https://doi.org/10.1109/CVPR.2015.7299154
2. Otani, M., Nakashima, Y., Rahtu, E., & Heikkilä, J. (2019). *Rethinking the Evaluation of Video Summaries.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 7596–7604.
3. TVSum50 Dataset and Reference Implementation: https://github.com/yalesong/tvsum

---

**Author:** Setayesh Rad

**Project:** Video Summarization Using Visual and Temporal Features

**Dataset:** TVSum50

**Repository:** https://github.com/sety-rad/video-summarization
