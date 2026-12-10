# Speech Emotion Recognition

IT1244 project by Farren Widjaja, Devin Nathaniel, and Tristan Kandou.

Identifies five emotions from AESDD audio recordings: anger, disgust, fear, happiness, and sadness. To run the project, follow sections 1 to 4 below. The results are explained in section 5. The full write-up is in [`report/IT1244_Team9_Report.pdf`](report/IT1244_Team9_Report.pdf).

## Results at a glance

All models are scored with leave-one-speaker-out cross-validation on 604 clips from 6 speakers, so every prediction is for a speaker the model never trained on.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Model 1: eGeMAPS + ANOVA + logistic regression | 60.3% | 0.599 |
| Model 2: eGeMAPS cascade | 61.9% | 0.613 |
| **Model 3: WavLM (layer 6) cascade** | **89.4%** | **0.893** |

WavLM embeddings lift accuracy by almost 30 points over the hand-crafted eGeMAPS features. The biggest gain is on disgust (F1 0.36 → 0.88), which the eGeMAPS models struggle to tell apart.

![Confusion matrices](figures/04_confusion_matrices.png)

![Per-speaker accuracy](figures/05_per_speaker_accuracy.png)

## 1. Extract the project and download the data

Unzip the project. The AESDD audio is **not** inside the ZIP because it is too large (about 390 MB). Download it first:

1. Open the data link: https://drive.google.com/drive/folders/1KJp2Is5E04NubJ40lGvzvaUlv5qqDfBS?usp=drive_link (the same link is in `links.txt`).
2. The shared folder is called `data`. Download it (right-click the folder, then **Download**) and unzip the downloaded file.
3. Put the unzipped `data/` folder next to the notebook. Keep the notebook, `data/`, and `features/` in the same folder.

The audio files must sit directly inside these folders:

- `data/anger/`
- `data/disgust/`
- `data/fear/`
- `data/happiness/`
- `data/sadness/`

For example: `data/anger/a01 (1).wav`.

Some unzip tools add an extra layer, such as `data/data/anger/`. If that happens, move the inner `data/` folder up so that `anger/`, `disgust/`, etc. are directly inside the `data/` folder next to the notebook.

Keep the audio files even if saved files are already present in `features/`. The notebook still checks the audio files when it starts.

## 2. Open the folder in VS Code

Install Python and VS Code if needed. In VS Code, install the **Python** and **Jupyter** extensions.

Choose **File → Open Folder** and select the folder containing the notebook. Open a terminal using **Terminal → New Terminal**.

## 3. Set up Python

Run the commands for your system in that terminal.

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install opensmile librosa soundfile scikit-learn pandas numpy matplotlib joblib torch transformers ipykernel
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install opensmile librosa soundfile scikit-learn pandas numpy matplotlib joblib torch transformers ipykernel
```

## 4. Run the notebook

1. Open the project's `.ipynb` file.
2. Click **Select Kernel** at the top right and choose the Python environment inside `.venv`.
3. Click **Run All**. Run the cells from top to bottom.
4. Check the first dataset output. The notebook expects **604 usable clips from 6 speakers**. The dataset has 605 files, and the notebook skips and lists one empty file (`sadness/s05 (3).wav`).
5. Wait for the final **Summary** table.

The notebook reuses `features/egemaps_features.csv` and `features/wavlm_layer6.npz` if present. Otherwise, it creates them from the audio. Model 3 needs internet access to download WavLM the first time it extracts audio features. It can run on the CPU; a compatible NVIDIA GPU is used automatically when available.

Saved features skip audio processing. The models are still trained and tested again.

## 5. Find the results

The notebook creates these folders automatically:

| Folder | Contents |
|---|---|
| `results/` | Scores and predictions. Start with `summary.csv` or `model_comparison.csv`. |
| `figures/` | Saved charts as PNG files. |
| `models/` | Trained models as `.joblib` files. |
| `features/` | Saved audio measurements used by the models. |

## If something fails

- **No AESDD files found:** check that the files are directly inside `data/anger/`, etc., rather than inside another nested `data/` folder.
- **Package not found:** select the `.venv` kernel and rerun the installation command.
- **Saved WavLM file does not match the file list:** set `USE_SAVED_EMBEDDINGS = False` and rerun from the top to rebuild it.
- **Model 3 cannot download WavLM:** check your internet connection, or set `RUN_MODEL_3 = False` to run Models 1 and 2.
