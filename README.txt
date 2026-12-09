# Pediatric-ICU-Outcome-Prediction

Analytical code and reproducibility materials for interpretable machine learning models predicting in-hospital mortality and prolonged pediatric ICU stays using physiological and diagnosis-related data from the Pediatric Intensive Care (PIC) database.

Access to the PIC data is administered by PhysioNet (https://physionet.org/content/picdb/1.1.0/). Use the original top-level CSV files in the extracted archive. The updated surgical table in V1.1.0 uses a different item dictionary.

The verification environment used Python 3.10.16. Install the listed package versions with python -m pip install -r requirements.txt and select that environment as the notebook kernel.

Run the notebooks in numerical order in a private data environment. The raw-table path is ../../paediatric-intensive-care-database-1.1.0 relative to the notebook working directory. Create the subdirectories "stats output" and "csv files" in that working directory. Notebook 01 includes the cohort and feature-construction cells through the export of revision_early_sv_features.csv. Notebook 02 creates the revised analytical cohort and admission diagnosis lookup. Notebooks 03 and 04 contain the mortality and LOS analyses, including exploratory cells. The saved source notebooks have been stripped of execution outputs.

To reproduce supplementary Table S11 after preparing the analytical cohort:
python sensitivity.py /path/to/top-level-pic-directory "/path/to/csv files/revised_early_prediction_dataset.csv"

Table S11 was reproduced with Python 3.10, pandas 2.3.3, NumPy 1.26.4, scikit-learn 1.5.2 and XGBoost 3.2.0. The script prints aggregate results. All datasets and generated patient-level intermediates belong in the credentialed environment.

Reproducing the publication artifacts
------------------------------------
Run the four notebooks in numerical order from a common working directory. The .tex files in the Overleaf package supply the typeset table rows, captions and multipanel layouts. The sources below identify how to regenerate the underlying values and panel files. Notebook cell positions are zero-based and include Markdown cells.

Main Table 1: the top-level PIC D_ITEMS dictionary entries SV1 through SV7.
Main Table 2: cohort and outcome construction in notebooks 01 and 02, mortality split in notebook 03 cell 14 and LOS split in notebook 04 cell 7.
Main Table 3: index-stay age, sex, care unit and LOS summaries in notebook 03 cells 81–85. The prolonged-stay count uses all eligible stays in notebook 04 cell 4. The retained measurement count comes from notebook 01 cell 13.
Main Table 4 and Tables S3–S4: notebook 03 cell 45 and notebook 04 cells 11, 13 and 28. The additional random-oversampling rows in Table S3 come from notebook 03 cells 59 and 61.
Tables S1–S2: the estimator definitions, grid searches and operating thresholds in notebook 03 (mortality) and notebook 04 (LOS). The threshold criteria use the training folds.
Tables S5–S8: notebook 03 cells 52, 54 and 55 for mortality, and notebook 04 cells 16 and 17 for LOS. Use the final selected-model probabilities for each outcome.
Table S9: count missing SV1_mean through SV7_mean in the index-stay mortality cohort and in the full LOS cohort. Divide by the corresponding cohort size.
Table S10: notebook 03 cells 45 and 69, and notebook 04 cell 19.
Tables S11–S12: run sensitivity.py as shown above. The script reports the matched-fold comparisons and retained measurement distributions, including the negative-value counts.

For Fig 1 run:
python cohort_figure.py /path/to/top-level-pic-directory "csv files/revised_early_prediction_dataset.csv" Fig1.pdf

Fig 2: notebook 02 cell 30 writes "image_output/Fig2.pdf". Use this file as figures/Fig2.pdf in Overleaf.
Fig 3: notebook 03 cell 94 writes Fig3A.pdf and notebook 04 cell 25 writes Fig3B.pdf. The plotting seed controls point placement in the SHAP display.
Supplementary Fig S1: notebook 03 cell 65 writes S1FigA.pdf and notebook 04 cell 18 writes S1FigB.pdf. The supplementary TeX file pairs the two calibration panels.
Supplementary Fig S2: notebook 03 cell 96 writes S2Fig.pdf using the grouped SHAP values in cell 95.

TIFF exports: Run notebooks 02–04 with notebooks/ as the working directory and Arial installed. The figure cells listed above also write 300 DPI, LZW-compressed .tif files to image_output/. For Fig 1, pass notebooks/image_output/Fig1.pdf as the output path when running scripts/cohort_figure.py from the repository root. The script writes Fig1.tif beside the PDF.
