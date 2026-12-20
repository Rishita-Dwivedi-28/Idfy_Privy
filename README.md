# Classifying 5M bank documents under ₹1,00,000 (cost-aware cascade)

A per-document cascade: checksum dedupe → format routing → thumbnail layout model → progressive OCR → validated rules →
text model → LLM (simulated) → human review, with a budget controller. All 15 classes from the brief; all format rows of the
brief's inventory (PDF text/scanned, JPG, TIFF, DOCX, PNG, EML, MSG, XLSX, TXT, PPTX, RTF, CSV, ZIP).

## Quick run (about 15 seconds, no data generation)
```
pip install -r requirements.txt
python run_eval.py
```
Reproduces every number in the approach doc (macro-F1, critical recall, cost per document, 5M projection, ablations, controller test,
sensitivity) from the included manifests, cached stage outputs and trained models. Or open `prototype_notebook.ipynb`
(results are already saved in it; run all cells to refresh).

## Try one file (real extraction, real OCR)
```
# OCR needs the tesseract binary:  macOS: brew install tesseract   Ubuntu: sudo apt install tesseract-ocr
python classify_file.py sample_files/pdf_scan_1.pdf
python classify_file.py sample_files/                # all 28 sample files, 2 per format
```
Prints the route, the stage that decided, the label and the estimated cost in rupees. The LLM is simulated: a document that would
reach it is reported as "ESCALATE TO LLM" rather than sent anywhere.

## Full rebuild from scratch (about 2 hours on one CPU core)
```
python gen_data.py ./bucket val 50 ; python gen_data.py ./bucket test_a 75 0 ; python gen_data.py ./bucket test_b 75 5000   # then merge test_a+test_b -> test.json
python gen_data.py ./bucket val_x 5 ; python gen_data.py ./bucket test_x 20                                                  # PPTX, MSG, RTF, CSV, ZIP
python -c "import docpipe as D; D.train_models()"
python -c "import docpipe as D; [D.build_cache(s) for s in ('val','val_x','test','test_x')]"                                    # real OCR; resumable
python run_eval.py
```

## What is real and what is simulated
- Real: the 3,674 sample files, text extraction, Tesseract OCR, thumbnail model, text model, rule validation,
  threshold calibration, the budget controller, and the wall-clock cost measurement.
- Synthesized: the document content (real bank documents are private). Includes phone photos, photocopies, faded pages, stamps,
  handwriting, logo-only headers, two-sided ID pages and unreadable pages; wording variants unseen in training.
- Simulated: the LLM (no API key used). Token counts are measured on real page-1 text; accuracy is an assumption swept 97%→70%.
- MSG files come from a minimal OLE writer; they parse with extract-msg but were not opened in Outlook.

## Cost method
Measured seconds × ₹4 per vCPU-hour (8-vCPU box at ₹32/hr) × 2.0 safety factor, + ₹0.033 per 1,000 object reads + LLM tokens at the rate card.
The 5M projection weights each format's measured cost by the brief's manifest shares (assumes 25% of PDFs are scanned).
Scoring uses unique documents only; two-sided ID/address pages accept either label.

## Files
`docpipe.py` pipeline, controller, cost model · `run_eval.py` metrics, ablations, projection · `classify_file.py` single-file demo ·
`gen_data.py` sample generator · `bucket/*.json` manifests · `artifacts/` cached stage outputs + trained models · `sample_files/` 28 demo files
