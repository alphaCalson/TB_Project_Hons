# TB shortcut study: code for VS Code (Windows)

This project represents the Honours reserch project conducted by **Calson Netshikulwe** which recieved a final mark of 88%. This project also gives a way of running the experimentation carried out to give specific results by the contributor. 

## 1. Folders

| Folder or file | What it holds |
|---|---|
| `run_all.py` | Runs all steps in order and writes the log |
| `src/study_settings.py` | Settings. The dataset location is here |
| `src/step0` to `src/step6` | The code, one file per step |
| `src/study_tools.py` | Functions used by several steps |
| `work/` | Small image copies, downloaded networks and features (made by the code) |
| `results/` | **Your** numbers, predictions, figures and logs (made by the code) |
| `reference_results/` | The numbers and figures used in the paper, for comparison |
| `paper/` | The paper in Word |
| `docs/ANALYSIS_PLAN.md` | The plan, and the analyses added later |
| `docs/FORMULAS.md` | Every formula in the paper in plain words, and where it is in the code |
| `docs/EVIDENCE.md` | What to keep as evidence, and what it does and does not prove |

## 2. Before you start

1. Install **VS Code** (code.visualstudio.com).
2. Install **Python 3.12 or 3.13** (python.org) if you do not have it. Tick "Add python.exe to PATH". Your laptop already has 3.13.
3. Unzip this project to a short path, for example `C:\TB_Project`. Do not run it from inside the zip.
4. Keep about 10 GB of disk space free.
5. Keep your TBX11K dataset where it is. It is not in the zip, and the code only reads it.

## 3. Set up (once)

1. In VS Code choose **File > Open Folder** and select `TB_Project`. Click "Yes, I trust the authors".
2. If VS Code offers the **Python** extension, install it.
3. Choose **Terminal > New Terminal**. Paste these commands one at a time, and wait for each to finish:

```
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
```

The third command is a large download (a few GB) because it includes support for your NVIDIA card.

4. Open `src/study_settings.py` and check the `DATASET` line. alternatively Downlaod the dataset folder from https://www.kaggle.com/datasets/vbookshelf/tbx11k-simplified 
5. Check that everything is found:

```
.venv\Scripts\python src\step0_check_setup.py
```

It should end with "Everything is ready."

## 4. Run

First the small test. The first time, it downloads the pretrained networks (about 0.7 GB):

```
.venv\Scripts\python run_all.py --quick
```

If it ends with "ALL STEPS FINISHED", run the full study:

```
.venv\Scripts\python run_all.py
```

You can also use **Terminal > Run Task** and pick "1. Check setup", "2. Quick test" or "3. Full run".

Step 2 shows how many minutes are left. If it stops for any reason, run the same command again: it continues where it left off. Plug the laptop in and switch off sleep mode.

## 5. Where the results are

| File in `results/` | Content | In the paper |
|---|---|---|
| `main_results.json` | 12 classifiers, confidence intervals, differences, repeated rows | Sections 4.1, 4.2, 4.8 |
| `exploratory_results.json` | Simple statistics, training size, calibration, screening | Sections 4.2 to 4.7 |
| `predictions.csv` | Prediction for every test image | |
| `figures/` | Figures 1 to 6 | |
| `comparison_with_paper.txt` | Your numbers next to the paper's numbers | |
| `logs/` | Record of every run | |

Differences up to about 0.01 from the paper are expected, because graphics cards and processors round numbers differently. If you submit the paper with your own run as the source, use your own numbers everywhere.

## 6. What each step does

0. **Check setup.** Looks for the packages, the graphics card and the dataset.
1. **Prepare images.** Makes 320 x 320 greyscale copies and a hash of each file. Finds the 126 identical copies.
2. **Extract features.** A public network marks the lungs. Each X-ray becomes four inputs: whole image, lungs only, lungs removed, lung outline only. ViT-B/16, ResNet50 and EfficientNet-B0 turn each input into a list of numbers.
3. **Main analysis.** Trains a logistic regression for each input and network. Settings and the decision threshold come only from the development images. Then it tests on the internal and external sets.
4. **Exploratory analyses.** Simple image statistics, training size, calibration, lesion types, screening numbers.
5. **Figures.** Draws Figures 1 to 6.
6. **Compare.** Puts your results next to the paper's results.

## 7. Problems

| Message | What to do |
|---|---|
| `python` is not recognised | Reinstall Python with "Add python.exe to PATH" ticked, then reopen VS Code |
| Dataset parts are `MISSING` | Correct `DATASET` in `src/study_settings.py`. The folder must contain `imgs`, `lists` and `annotations` |
| "Graphics card: not available" | Update the NVIDIA driver, then repeat the third command in part 3 with `--force-reinstall` added. The code also runs without the card, but slowly |
| `CUDA out of memory` | Close games and browsers, then run again |
| A download fails | Check the internet connection and run the same command again |
| No space left | Free some space. After a successful run you may delete the `work` folder |
