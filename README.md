# SMILES2DTA(DTC)\_Demo

🔬 **SMILES2DTA(DTC)\_Demo** is a Streamlit web application that predicts drug-target binding affinity using a trained deep learning model. It processes drug SMILES strings and protein sequences as inputs and provides the predicted binding affinity in both pKd/pIC50 scores and molar concentrations (nM/µM).

---

## Related Publication

This project is based on the following published research paper:

**SMILES2DTA: a CNN-based approach for identifying drug candidates and predicting drug-target binding affinity**  
[Hasanul Mukit, Sayeed Hossain, Mirza Milan Farabi, Mehrab Zaman Chowdhury, Ahmed Iqbal Pritom & Humayan Kabir Rana]  
[Neural Computing & Applications by Springer], [2024].  
Link: [https://doi.org/10.1007/s00521-024-10814-x]

Please check the publication for a detailed explanation of the model and methodology.

## Features

- **Deep Learning Prediction**: Predicts binding affinity using a trained CNN model.
- **Dual Modes**: Supports both **Single Prediction** (interactive) and **Batch Prediction** (file upload).
- **Unit Conversion**: Displays results as raw pKd/pIC50 scores and automatically converts them to nanomolar (nM) or micromolar (µM) concentrations for easier interpretation.
- **Data Export**: Allows downloading batch results as a CSV file.
- **User-friendly Interface**: Clean and modern design powered by Streamlit.

---

## How It Works

The application uses a trained Convolutional Neural Network (CNN) to analyze the chemical structure of a drug (represented as a SMILES string) and the amino acid sequence of a target protein.

1.  **Input**: The user provides drug SMILES string(s) and a protein sequence.
2.  **Preprocessing**: The app tokenizes the inputs and pads them to fixed lengths (85 for SMILES, 1200 for Protein).
3.  **Prediction**: The model predicts the binding affinity score (pKd/pIC50).
4.  **Conversion**: The score is converted to molar concentration ($10^{-Score}$). Higher scores indicate stronger binding (lower molar concentration).

## Usage Instructions

### Single Prediction
1.  Select **Single Prediction** from the "Prediction Mode" options.
2.  Enter the **Drug SMILES String**.
3.  Enter the **Target Protein Sequence**.
4.  Click **Predict Binding Affinity**.
5.  View the predicted score and the converted affinity value (e.g., in nM).

### Batch Prediction
1.  Select **Batch Prediction (from File)** from the "Prediction Mode" options.
2.  Upload a file containing a list of SMILES strings.
    *   **CSV File (.csv)**: Should have a column named 'smile', 'smiles', or 'drug'. If not found, the first column is used.
    *   **Text File (.txt)**: Should contain one SMILES string per line.
3.  Enter the **Target Protein Sequence** (this sequence will be tested against all uploaded SMILES).
4.  Click **Predict for All**.
5.  View the results table and click **Download Results as CSV** to save the predictions.

## Technologies Used

- Python
- Streamlit
- TensorFlow/Keras
- Pandas
- Numpy
- Pickle
- Jupyter Notebook

---

### Acknowledgments

- This dashboard was created as part of a research project to simplify and improve drug-target binding affinity prediction.
