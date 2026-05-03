# Models folder

Place trained model weights here.

## Required files

| File | Source | Purpose |
|------|--------|---------|
| `Severity_classifier.pkl` | Rohan's fastai notebook (`severity_classification.ipynb`) | Classifies pothole severity into S/A/B/C |

## Notes

- The YOLO detector weights (`best.pt`) are loaded from `../runs/detect/runs/road_damage_india/weights/best.pt` (your trained model). They do **not** need to be copied here.
- If `Severity_classifier.pkl` is missing, the app still runs — it will just skip the severity rating step.
