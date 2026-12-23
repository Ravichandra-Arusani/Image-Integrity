# Local demo runbook

## Before the presentation

- Use the project machine where `models/imageintegrity_v1.onnx` is available. The model binary is excluded from Git; a fresh clone will not contain it automatically.
- Keep the project virtual environment and installed frontend dependencies ready.
- Prepare a JPG or PNG containing one clear primary face. Use an image you have permission to show. Do not use the frozen test samples as demo input.
- The app analyzes still images only. It does not prove authenticity, and the frozen external evaluation showed weak transfer.

## Start the backend

From the repository root in PowerShell:

```powershell
./scripts/run_backend.ps1
```

Confirm `http://127.0.0.1:8000/api/health` responds and open `/status` in the frontend to confirm that the model is loaded.

## Start the frontend

Open a second PowerShell window at the repository root:

```powershell
./scripts/run_frontend.ps1
```

Use the Vite URL printed in that window. If port 5173 is already occupied, Vite may choose another port; confirm the browser can reach the backend before presenting. The backend's default CORS list currently permits localhost and 127.0.0.1 on port 5173.

## Demo sequence (3–5 minutes)

1. Open **Status** and show the API and trained model status.
2. Open **About** and briefly explain the scope and measured evaluation results.
3. Open **Analyze**, select the prepared face image, and run the analysis.
4. Point out the verdict, model output score, detected face preview, and frequency visualization. Explain that the frequency panel is descriptive and Grad-CAM is not available.
5. Show the limitation notice, then open **History** to show the locally stored record.
6. If time allows, submit one feedback label and explain that it records reviewer feedback only; it does not retrain the model.

## Recovery

- **Model not loaded:** check that `models/imageintegrity_v1.onnx` exists and that ONNX Runtime is installed in `.venv`; restart the backend.
- **Browser cannot reach API:** check backend startup and port 8000. If Vite selected a port other than 5173, restart Vite on 5173 or add that exact local origin to `IMAGE_INTEGRITY_ALLOWED_ORIGINS` before starting the backend.
- **No face detected:** use a clear, front-facing face photo with one primary face; the current Haar detector can miss valid faces.
- **Analysis fails:** show the error, explain the supported JPG/JPEG/PNG and single-face scope, then use the prepared image. Do not claim the failure was a successful analysis.
