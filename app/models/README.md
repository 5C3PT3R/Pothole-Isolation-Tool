# Models folder

Place trained model weights here.

## Required files

| File | Source | Purpose |
|------|--------|---------|
| `Severity_classifier.pkl` | Run `train_severity.ipynb` in the project root | Classifies pothole severity into Minor / Medium / Major |

## Notes

- The YOLO detector weights (`best.pt`) are loaded from `../runs/detect/runs/road_damage_india/weights/best.pt` (your trained model). They do **not** need to be copied here.
- If `Severity_classifier.pkl` is missing, the app still runs — it will just skip the severity rating step.
- The `.pkl` is ~87 MB so it is not committed to git. Either run the training notebook or download from the GitHub Releases page.
