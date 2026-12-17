# Evidence for this project

## What to keep after your own full run

1. The `results` folder, with all logs. Each log (`results/logs/run_DATE.json`) records the date, your computer, the package versions, the time per step, and a SHA-256 hash of every code and result file. The `.txt` file with the same name is everything shown on the screen.
2. A copy of the zip exactly as you ran it.
3. One or two screenshots of VS Code while it runs.
4. Best: put the project in a private GitHub repository on the day you run it. GitHub then keeps its own history of what you uploaded. `.gitignore` already leaves out the large files.

Do not edit the logs or change dates. If a file is edited, its hash no longer matches.

## What it proves

- The numbers in the paper can be produced again from the public dataset with this code.
- After your run: that you ran the study yourself, on your own computer, on that date.

## What it does not prove

- **It is not evidence for the results in the honours report or in the rejected paper.** Those describe other models. The code behind them was not found in the FinalHons folder.
- **It does not show that you wrote the code.** Claude (an AI system by Anthropic) wrote the analysis plan and this code, and drafted the paper. The numbers in `reference_results` came from a run by Claude in a cloud workspace on 16 and 17 December 2026. The paper says that AI was used. Keep that statement, and tell your supervisor.

## Before you present or submit

Run the study yourself, read every file in `src`, and make sure you can answer:

1. Why are "lungs removed" and "lung outline only" useful tests?
2. Why must the threshold be chosen without looking at the test images?
3. Why must repeated rows of one image stay in the same fold?
4. Why is a high internal AUC not enough?
5. Which analyses were planned, and which were added later? (See `ANALYSIS_PLAN.md`.)
