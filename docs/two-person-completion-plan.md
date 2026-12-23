# Two-person project completion plan

Updated: 2026-12-18

## Target outcome

Deliver a reproducible academic project with a working local demo, an evidence-based report, a clear presentation, and claims that match the measured results. The current M01 baseline is complete, but the external sample result is weak. The project must present that result plainly and must not claim reliable real-world deepfake detection.

## Current starting point

- FastAPI + React app, SQLite history, upload validation, frequency visualizations, and the local ONNX model are present.
- M01 EfficientNet-B0 was evaluated on a sealed 120-image OpenForensics test set: 95.8% accuracy, 0.957 fake-class F1, and 0.968 ROC-AUC.
- The frozen 500-image external sample scored 41.6% accuracy, 0.207 fake-class F1, and 0.353 ROC-AUC. This indicates weak transfer on that sample.
- The external archive has source/class confounding and unresolved provenance and usage terms. It is not qualified as the main manipulation dataset.
- Grad-CAM is not implemented. The ONNX model exists locally (`models/imageintegrity_v1.onnx`) but is excluded from Git.
- Person N's evidence deliverables (`ImageIntegrity_Paper_Phased_Revision.docx`, `ImageIntegrity_Presentation.pptx`, `docs/evidence-to-claim-checklist.md`, `docs/viva-qa.md`, and `docs/figures/`) are present; genuine live app screenshots remain pending capture from the running local app.

## Ownership

### Person M — application and demo

1. **Run and inspect the app**
   - Start the backend and frontend using the README instructions.
   - Confirm the status page reports the model as loaded.
   - Walk through upload, face detection, analysis, result display, frequency panel, history, and feedback.
   - Record failures and fix demo-blocking issues, especially confusing errors and stale UI state.
2. **Make the demo presentation-ready**
   - Improve labels and explanatory copy so confidence is not presented as proven real-world accuracy.
   - Make the model version, supported inputs, and limitations easy to find.
   - Confirm the demo machine has the ignored ONNX file and required packages.
   - Capture genuine screenshots from the running application; do not fabricate predictions or artifacts.
3. **Package the demo**
   - Write a short run/demo guide with startup commands, sample-input requirements, and recovery steps.
   - Provide a 3–5 minute demo script and note which sample images are permitted to use.
   - Hand Person N the final app screenshots and verified app behavior for the report and slides.

**M deliverables:** stable demo flow, screenshots, run guide, demo script, list of known app limitations.

### Person N — research evidence and final materials

1. **Lock the evidence and claims**
   - Use the existing M01 and external-evaluation journals and run artifacts as the source of truth.
   - Verify all reported numbers, sample sizes, class definitions, and confusion matrices against the saved metrics.
   - Clearly distinguish measured results, implementation status, and future work.
   - State that the external sample performed poorly and that the supplied archive is source-confounded and not a qualified manipulation benchmark.
2. **Complete the report**
   - Update the existing project paper so its scope and claims match the implemented still-image system.
   - Describe method, data selection/splits, training, evaluation, app architecture, results, limitations, and future work.
   - Remove or mark as planned any temporal analysis, trained frequency fusion, Grad-CAM, or robust deployment claims that are not implemented.
   - Include genuine app screenshots supplied by Person M and readable result tables/figures.
3. **Prepare the presentation and viva notes**
   - Create a concise slide deck: problem/scope, system flow, data and methodology, app demo, M01 results, external result, limitations, conclusion/future work.
   - Add speaker notes or a one-page viva Q&A with likely questions about the external performance, source confounding, dataset licensing, and why Grad-CAM is absent.

**N deliverables:** corrected final report, slide deck, metric tables/figures, viva Q&A, evidence-to-claim checklist.

## Shared schedule and checkpoints

| Checkpoint | Person M | Person N | Exit condition |
| --- | --- | --- | --- |
| 1. Baseline handoff | Run app and inventory blockers; confirm local model availability | Audit saved metrics and identify claims in the current paper that need correction | Shared list of verified features, measured results, and limitations |
| 2. Build | Fix demo-blocking app issues; capture real screenshots | Revise report and produce result tables from saved artifacts | App path works; written results match the journals and JSON artifacts |
| 3. Package | Finish run guide and timed demo script | Finish slides and viva notes using the screenshots | Both can present the app and explain results consistently |
| 4. Rehearse and release | Run the demo from a fresh start and record any recovery steps | Check slide/report numbers and rehearse the explanation of weak external transfer | Setup, demo, report, and slides agree; no unsupported claims remain |

## Dependency and handoff rules

- Person M should give Person N screenshots only after the app is running with the reported model status and actual output.
- Person N should cite the saved run artifacts and journals; do not derive new claims from memory or alter frozen evaluation results.
- If app behavior cannot be reproduced, label it as unavailable in the deliverables rather than implying it works.
- If no qualified manipulation dataset becomes available, finish the project as an honest baseline study and list the M02 data qualification as future work. Do not train on the source-confounded archive as if it established manipulation detection.
- Do not claim Grad-CAM, frequency-model fusion, video analysis, or real-world accuracy unless those features are implemented and supported by new evidence.

## Final acceptance checklist

- [ ] Backend and frontend start from the documented commands.
- [ ] Model status is verified on the presentation machine; the ONNX file is available there.
- [ ] One supported image completes upload, face detection, analysis, and result display.
- [ ] Unsupported file and no-face behavior are understandable during the demo.
- [ ] Screenshots show genuine application output and are included in the report/slides.
- [ ] M01 and external metrics match the saved evaluation files; the poor external result is visible.
- [ ] Report separates implemented work, measured outcomes, and planned work.
- [ ] Slides, demo script, setup guide, and report tell the same story.
- [ ] Limitations include weak transfer, small pilot size, dataset/source caveats, and missing Grad-CAM.
- [ ] Both presenters can explain each other's section and answer questions about the evidence.

## Suggested presentation split

- **Person M:** system architecture, app workflow, live demo, deployment/setup details.
- **Person N:** research question, datasets and protocol, training/evaluation, results, limitations, and future work.
- **Both:** opening, conclusion, and questions. Each person should understand the full project rather than only their assigned slides.
