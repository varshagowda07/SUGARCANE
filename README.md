# Sugarcane Leaf Disease Classification — Streamlit App

## Included features
- Image upload with extension, file-size, decode, and minimum-dimension validation.
- RGB conversion and resize to 224×224, matching the project input contract.
- Select EfficientNetB0, MobileNetV2, MobileNetV3Large, or weighted soft-voting ensemble.
- Class probabilities and predicted disease label.
- Optional Grad-CAM heatmap and overlay for individual model or ensemble.
- Project overview, dataset split, methodology, held-out test metrics, confusion matrices, and downloadable research artifacts.

## Run locally
1. Extract this ZIP.
2. Open a terminal in the extracted `sugarcane_streamlit_app` folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the app:
   `streamlit run app.py`

The `sugarcane_complete_project` folder must remain beside `app.py`.

## Input validation
Accepted image types: JPG, JPEG, PNG, BMP, WEBP. Maximum size: 10 MB. Images smaller than 32×32 are rejected. Images are EXIF-corrected, converted to RGB, and resized to 224×224.

## Ensemble
Uses the supplied validation-optimized weighted soft-voting weights:
- EfficientNetB0: 0.30
- MobileNetV2: 0.50
- MobileNetV3Large: 0.20

## Research results
The performance page reads the supplied `FINAL_test_model_comparison.csv`. Reported held-out test results include:
- Logistic Regression stacking macro-F1: 0.8651; accuracy: 0.8993.
- Weighted soft voting macro-F1: 0.8627; accuracy: 0.8934.

These are historical experiment results from the provided artifacts, not a live evaluation of uploaded images.

## Important limitations
- Grad-CAM is attempted using the nested CNN backbone graph. If a saved model graph is not compatible, the app still returns the prediction and displays a Grad-CAM warning.
- This is a research prototype, not a certified diagnostic system. A prediction is not a substitute for expert inspection.
