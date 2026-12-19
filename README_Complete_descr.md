# In-Situ PGM Mineral Association & Perimeter Locking Analysis (PyTorch SegNet)

A modular, portable PyTorch pipeline for quantitative 5-class mineral phase segmentation, TESCAN Clara FE-SEM BSE scale calibration, instance extraction, and **in-situ mineral association / perimeter locking** analysis on Bushveld Complex thin sections (sample `HW29-14-PGM-altered`) from Harriet's Wish (Bushveld N Limb).

---

## Key Technical Distinctions & Bright-Phase Verification

- **In-Situ Mineral Association / Perimeter Locking vs. Particle Liberation**:
  Technically mineral liberation is the result of a physical process and it is measured on crushed, size-fractionated particulate epoxy mounts. On an **intact polished thin section**, the perimeter enclosure coefficient $C_{\text{Alt}} \in [0.00, 1.00]$ quantifies **in-situ mineral association / perimeter locking**, also called Mode of Occurrence (MOC) serving as a spatial predictor to understand and guide potential comminution liberation and flotation challenges, rather than direct crushed-particle liberation.
- **Independent Bright-Phase Verification (SEM-EDS Spectra)**:
  `HW29-14` thin sections host several high-$\bar{Z}$ phases with overlapping BSE grey levels—including **Bi–Te PGMs**, **galena ($\text{PbS}$)**, **sperrylite ($\text{PtAs}_2$)**, and **$\text{Au–Ag}$ alloys**. Because BSE brightness alone cannot uniquely distinguish Bi–Te PGMs from other bright phases, all **13 segmented grains (`PGM_1`–`PGM_13`) were already independently verified as Bi–Te PGMs via SEM-EDS spectra** (documented in a separate SEM-EDS spectra file).

---

## Repository Structure

```text
pgm_insitu_association/
├── src/
│   ├── __init__.py          # Package exports
│   ├── model.py             # Shared SegNet architecture, PipelineConfig, PyTorch perimeter head, checkpoint I/O
│   ├── processing.py        # BSE loading, TESCAN scale calibration, 3-ch features, 95% Plagioclase + Hole priors, metrics & plots
│   ├── train_eval.py        # Stratified patch sampler, hybrid CE + SCST RL + TV trainer & IoU/Dice/F1 evaluator
│   └── deploy.py            # Scalable batched tiled inference & single/batch CSV/JSON/PNG deployment
├── notebooks/
│   └── PGM_InSitu_Association_Walkthrough.ipynb   # Thin interactive notebook calling `src.*`
├── assets/                  # Publication-ready diagnostic & Viridis locking figures
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocessing & Prior Inspection (`src.processing`)
Calibrate pixel scale from TESCAN TIFF metadata, compute the 3-channel feature representation (`[BSE, Local Mean, Local Std]`), and inspect the 95% Plagioclase similarity & Hole/Void priors:
```bash
python -m src.processing \
    --image path/to/HW29-14-PGM-altered_crop_test.png \
    --annotations path/to/HW29_pgm_highlight.json \
    --scale-ref-tif path/to/HW29-14-PGM-altered.tif \
    --output-dir outputs/processing
```

### 3. Training & Pixel-Wise Evaluation (`src.train_eval`)
Train or fine-tune using hybrid weighted Cross-Entropy + Self-Critical Reinforcement Learning (SCST) + Total Variation spatial continuity loss, followed by automated IoU / Dice / F1 evaluation:
```bash
# Train + Evaluate
python -m src.train_eval \
    --image path/to/HW29-14-PGM-altered_crop_test.png \
    --annotations path/to/HW29_pgm_highlight.json \
    --init-checkpoint path/to/segnet_HW29_continuous_plag_rl.pth \
    --scale-ref-tif path/to/HW29-14-PGM-altered.tif \
    --epochs 16 --batch-size 8 --n-samples 240 \
    --output-dir outputs/train_eval

# Evaluation only on an existing checkpoint
python -m src.train_eval --eval-only \
    --checkpoint path/to/segnet_HW29_continuous_plag_rl.pth \
    --image path/to/HW29-14-PGM-altered_crop_test.png \
    --annotations path/to/HW29_pgm_highlight.json \
    --scale-ref-tif path/to/HW29-14-PGM-altered.tif \
    --output-dir outputs/eval
```

### 4. Scalable Model Deployment (`src.deploy`)
Run batched sliding-window inference (`256×256` tiles, 2D sine blending, automatic CUDA AMP when available) on a single micrograph, folder, or glob pattern:
```bash
# Single micrograph
python -m src.deploy \
    --input path/to/HW29-14-PGM-altered_crop_test.png \
    --checkpoint path/to/segnet_HW29_continuous_plag_rl.pth \
    --scale-ref-tif path/to/HW29-14-PGM-altered.tif \
    --output-dir outputs/deploy

# Batch directory / glob deployment
python -m src.deploy \
    --input "path/to/sem_micrographs/*.tif" \
    --checkpoint path/to/segnet_HW29_continuous_plag_rl.pth \
    --tile-batch-size 16 \
    --output-dir outputs/batch_deploy
```

### 5. Interactive Notebook
Open [`notebooks/PGM_InSitu_Association_Walkthrough.ipynb`](notebooks/PGM_InSitu_Association_Walkthrough.ipynb) to walk interactively through preprocessing, validation, and deployment using the modular `src/` package.

---

## Methodology & Architecture

```mermaid
graph TD
    In["3-Channel Input (BSE, 9x9 Local Mean, 9x9 Local Std)"] --> E1["Encoder 1 (C=32) + 2x2 MaxPool"]
    E1 --> E2["Encoder 2 (C=64) + 2x2 MaxPool"]
    E2 --> E3["Encoder 3 (C=128) + 2x2 MaxPool"]
    E3 --> E4["Encoder 4 (C=256) + 2x2 MaxPool"]
    E4 --> D4["Decoder 4 (C=128) + MaxUnpool4"]
    D4 --> D3["Decoder 3 (C=64) + MaxUnpool3"]
    D3 --> D2["Decoder 2 (C=32) + MaxUnpool2"]
    D2 --> D1["Decoder 1 (C=32) + MaxUnpool1"]
    D1 --> Out["1x1 Conv Classifier (5 Mineral/Void Classes)"]
    Out --> Head["PyTorch Morphological Perimeter Adjacency Head (F.max_pool2d)"]
```

1. **Instrument Scale Calibration (`src/processing.py`)**:
   Reads TESCAN Essence Tag `50431` (`PixelSizeX = 1.5674028e-8 m/px`), verified against the $10\ \mu\text{m}$ visual scale bar ($638.0\text{ px} \rightarrow \mathbf{15.674\text{ nm/px}}$, $0.015674\ \mu\text{m/px}$) on a $20.31 \times 29.84\ \mu\text{m}$ ($606.22\ \mu\text{m}^2$) crop.
2. **95% Plagioclase Statistical Similarity & Hole/Void Hysteresis (`src/processing.py`)**:
   Derives the 95% confidence window ($\mu_{\text{BSE}} = 27.76 \pm 1.46$, $[24.9, 30.6]$, smooth local variance $\sigma_{\text{local}} \le 1.85$) from manual annotations, isolating pristine Plagioclase from higher-$Z$ alteration silicates and dark topographic pits ($\text{BSE} \le 23.5$).
3. **Class-Imbalance Handling & Hybrid RL Optimization (`src/train_eval.py`)**:
   - **Stratified `256×256` Patch Oversampling**: samples $25\%$ Hole/Void, $25\%$ Plagioclase, $25\%$ Alteration silicate, $13\%$ Bi–Te PGM, and $12\%$ Chalcopyrite BMS with 8-fold dihedral augmentations.
   - **Composite Loss**: $L_{\text{total}} = 2.0\,L_{\text{CE}} + 0.5\,L_{\text{SCST}} + 0.8\,L_{\text{exp}} + 0.25\,L_{\text{TV}}$ with class weights $[1.2, 1.1, 1.2, 2.5, 3.0]$, a $-15.0$ penalty against false BMS beam-bloom halos around silicate-hosted PGMs, a $-12.0$ penalty against Hole/Plagioclase confusion, and Total Variation smoothing.

---

## Model Validation, Resolution Limits & Stereological Bias

### Spatial Resolution & Stereological Limits
- **Pixel Resolution & Shell Width**: $15.674\text{ nm/pixel}$ ($245.68\text{ nm}^2/\text{px}$); exterior boundary shell $S_k = (M_k \oplus B_4) \setminus M_k$ spans $4\text{ pixels}$ ($62.7\text{ nm}$).
- **Minimum Reliable Diameter & Pixel Stair-Stepping**: Accurate perimeter-locking ratios generally require $D_{\text{eq}} \gtrsim 15\text{–}20\text{ px}$ ($\approx 0.24\text{–}0.31\ \mu\text{m}$). While `PGM_1`–`PGM_10` ($D_{\text{eq}} = 0.27\text{–}1.40\ \mu\text{m}$) satisfy this criterion, finest grains **`PGM_11`–`PGM_13`** ($D_{\text{eq}} = 0.176\text{–}0.188\ \mu\text{m}$, $99\text{–}113\text{ px}$) approach the **pixel stair-stepping / boundary discretization limit**.
- **2D-to-3D Stereological Bias**: Random 2D sectioning cuts underestimate true 3D diameters—especially for high-aspect-ratio grains like `PGM_3` (aspect ratio $4.07$)—and yield conservative upper-bound estimates of in-situ enclosure compared to full 3D surface exposure.

### Pixel-Wise Validation Metrics (`IoU`, `Dice / F1`, `Precision`, `Recall`)

#### 1. Sparse Manual Ground-Truth Annotated ROIs on `HW29-14-PGM-altered` ($196,751\text{ px}$, In-Sample ROIs)
| Class | Annotated Pixels | IoU | Dice / F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plagioclase (95% core)** | 77,466 | **0.9045** | **0.9498** | 0.9482 | 0.9515 |
| **Alteration silicate** | 112,076 | **0.9326** | **0.9651** | 0.9674 | 0.9629 |
| **Hole / Void (pit cores)** | 7,209 | **0.9667** | **0.9831** | 0.9667 | 1.0000 |

#### 2. Full-Image 5-Class Reference Agreement on `HW29-14-PGM-altered` ($2,467,584\text{ px}$)
| Class | IoU | Dice / F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Plagioclase** | **0.8332** | **0.9090** | 0.9111 | 0.9069 |
| **Alteration silicate** | **0.9718** | **0.9857** | 0.9901 | 0.9814 |
| **Chalcopyrite (BMS)** | **0.9638** | **0.9816** | 0.9737 | 0.9895 |
| **Bi–Te PGM** | **0.9096** | **0.9527** | 0.9303 | 0.9762 |
| **Hole / Void** | **0.8661** | **0.9283** | 0.8661 | 1.0000 |
| **Macro Average** | **0.9089** | **0.9515** | **0.9343** | **0.9708** |

#### 3. Upstream Manual Ground-Truth Bi–Te PGM Benchmark (`segnet_annotated_e20`)
- **Bi–Te PGM** ($74,257$ manual GT pixels): **IoU = 0.9519**, **Dice / F1 = 0.9754**, **Precision = 0.9660**, **Recall = 0.9849**, **Boundary F1 (2 px) = 0.6971**. *(Cross-sample generalization on unseen thin sections requires validation against held-out, manually masked and EDS-verified micrographs.)*

---

## Summary Results & Visual Gallery

### Modal Mineralogy & Population Perimeter Locking (`HW29-14-PGM-altered`)
| Phase / Feature | Total FOV % | Void-Free Solid % | Area ($\mu\text{m}^2$) | Mean BSE | Bi–Te PGM Perimeter Contact | BMS Perimeter Contact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Alteration silicate** | **71.17%** | **72.92%** | 431.46 | 40.4 | **86.58%** | **96.11%** |
| **Chalcopyrite (BMS)** | **19.27%** | **19.74%** | 116.79 | 108.1 | **11.31%** | *—* |
| **Plagioclase (95% Similar)** | **6.40%** | **6.56%** | 38.80 | 27.8 | **0.00%** | **0.37%** |
| **Hole / Void** | **2.39%** | *—* | 14.50 | 21.8 | **2.11%** | **0.59%** |
| **Bi–Te PGM** *(13 EDS-verified grains)* | **0.77%** | **0.79%** | 4.67 | 219.1 | *—* | **2.93%** |

### 1. 5-Class Phase Segmentation (95% Plagioclase Similarity & Holes)
![5-Class Phase Segmentation](assets/HW29_continuous_plagioclase_comparison.png)

### 2. Modal Mineralogy Bar Charts (Total FOV & Void-Free Solid Mode)
![Modal Mineralogy Bar Charts](assets/HW29_modal_mineralogy_bar_chart.png)

### 3. PGM & BMS Instance Perimeter Locking Percentages
![PGM and BMS Perimeter Locking](assets/HW29_pgm_bms_perimeter_contacts_bar_chart.png)

### 4. Size-Sorted Extracted Bi–Te PGMs (Viridis Locking Coefficient & BSE `Deq`)
![Extracted PGMs Sorted by Size](assets/HW29_extracted_pgms_sorted_by_size.png)

### 5. In-Situ Bi–Te PGM Association Line-Up with 3-px Contact Rims
![In-Situ PGM Mineral Association Grid](assets/HW29_pgm_liberation_viridis_grid.png)
