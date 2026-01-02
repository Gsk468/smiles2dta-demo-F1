import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import pandas as pd
import io

# Set Streamlit page config
st.set_page_config(page_title="SMILES2DTA (Demo)", page_icon="🔬", layout="centered")

# Load your trained model
@st.cache_resource
def load_resources():
    model = load_model('mDTBA_v1dtc.h5', compile=False)
    with open('tokenizer_smi.pkl', 'rb') as file:
        tokenizer_smi = pickle.load(file)
    with open('tokenizer_pro.pkl', 'rb') as file:
        tokenizer_pro = pickle.load(file)
    return model, tokenizer_smi, tokenizer_pro

model, tokenizer_smi, tokenizer_pro = load_resources()

st.markdown('<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">', unsafe_allow_html=True)
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to left top, #bdff95, #6abea0);
        font-family: 'Poppins', sans-serif;
    }
    .main {
        background-color: #f5f7fa;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0px 4px 12px rgba(0, 0, 0, 0.1);
    }
    
    .header {
        color:rgb(2, 25, 63);
        font-size: 32px;
        text-align: center;
        font-weight: bold;
        margin-bottom: 20px;
        font-family: 'Poppins', sans-serif;

    }
     /* Button hover effect */
    button {
        background: linear-gradient(to left top, #16ac33, #64faec);
        font-weight: bold;
        transition: all 0.3s ease-in-out;
        font-family: 'Poppins', sans-serif;
    }
    button:hover {
        background: linear-gradient(to left top, #43e45e, #54befd);
        transform: scale(1.05);
    }
    .footer {
        text-align: center;
        margin-top: 50px;
        color: #000;
        font-size: 14px;
        font-family: 'Poppins', sans-serif;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="header">🔬 SMILES2DTA (Demo):Binding Affinity Prediction</div>', unsafe_allow_html=True)

# Info Section
st.info("Predict drug-target binding affinity based on SMILES strings and target protein sequences. The model predicts pKd/pIC50 values (negative log10 of Molar affinity).")

# Mode Selection
st.subheader("Prediction Mode")
mode = st.radio("Select Mode", ("Single Prediction", "Batch Prediction (from File)"))

# Helper functions
def predict_batch(smiles_list, protein_sequence):
    # Preprocess inputs
    drug_seqs = tokenizer_smi.texts_to_sequences(smiles_list)
    drug_padded = pad_sequences(drug_seqs, truncating="post", padding="post", maxlen=85)

    protein_seq = tokenizer_pro.texts_to_sequences([protein_sequence])
    protein_padded_single = pad_sequences(protein_seq, truncating="post", padding="post", maxlen=1200)

    # Repeat protein sequence to match number of drugs
    protein_padded = np.repeat(protein_padded_single, len(smiles_list), axis=0)

    # Predict
    predictions = model.predict([drug_padded, protein_padded])
    return predictions.flatten()

def convert_affinity(p_value):
    """Converts pKd/pIC50 to nanomolar (nM) and micromolar (uM)"""
    molar = 10 ** (-p_value)
    nm = molar * 1e9
    um = molar * 1e6
    return nm, um

def format_affinity(p_value):
    nm, um = convert_affinity(p_value)
    if nm < 1000:
        return f"{nm:.2f} nM"
    else:
        return f"{um:.2f} µM"

if mode == "Single Prediction":
    # Input fields
    st.subheader("Input Data")
    drug_smiles = st.text_input("Enter Drug SMILES String:")
    protein_sequence = st.text_area("Enter Target Protein Sequence:")

    # Prediction button
    if st.button("Predict Binding Affinity"):
        if not drug_smiles or not protein_sequence:
            st.error("Please enter both SMILES string and protein sequence!")
        else:
            # Reusing the batch function for single prediction
            predicted_affinity = predict_batch([drug_smiles], protein_sequence)[0]
            converted_val = format_affinity(predicted_affinity)

            st.success(f"Predicted Binding Affinity (pKd/pIC50): {predicted_affinity:.4f}")
            st.info(f"Converted Affinity: **{converted_val}** (Molar concentration: {10**(-predicted_affinity):.2e} M)")

else: # Batch Prediction
    st.subheader("Batch Input Data")

    uploaded_file = st.file_uploader("Upload SMILES List (CSV or TXT)", type=["csv", "txt"])
    protein_sequence = st.text_area("Enter Target Protein Sequence (applied to all SMILES):")

    if uploaded_file is not None and protein_sequence:
        smiles_list = []

        try:
            if uploaded_file.name.endswith('.csv'):
                # Handle CSV with standard pandas read, which generally handles many encodings or defaults to utf-8.
                # If needed, can try-except specific encoding errors, but pd.read_csv is reasonably robust.
                # Adding encoding_errors='replace' could be safer but might corrupt data.
                # Let's try to read it; usually errors here are rarer than simple decode.
                try:
                    df = pd.read_csv(uploaded_file)
                except UnicodeDecodeError:
                    # Fallback for CSV if default utf-8 fails
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding='latin-1')

                # Try to find a column with 'smile' or 'drug' in the name, otherwise take the first column
                possible_cols = [col for col in df.columns if 'smile' in col.lower() or 'drug' in col.lower()]
                if possible_cols:
                    target_col = possible_cols[0]
                else:
                    target_col = df.columns[0]

                st.write(f"Using column '{target_col}' for SMILES.")
                smiles_list = df[target_col].astype(str).tolist()

            elif uploaded_file.name.endswith('.txt'):
                # Robust text reading
                content_bytes = uploaded_file.getvalue()
                try:
                    content_str = content_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    # Fallback to latin-1 which maps all bytes 0-255
                    content_str = content_bytes.decode("latin-1")

                stringio = io.StringIO(content_str)
                smiles_list = [line.strip() for line in stringio.readlines() if line.strip()]

            if st.button("Predict for All"):
                if not smiles_list:
                    st.error("No SMILES found in the uploaded file.")
                else:
                    with st.spinner(f"Predicting for {len(smiles_list)} SMILES strings..."):
                        predictions = predict_batch(smiles_list, protein_sequence)

                        # Create results DataFrame
                        results_df = pd.DataFrame({
                            'SMILES': smiles_list,
                            'Predicted pKd/pIC50': predictions
                        })

                        # Add converted columns
                        results_df['Affinity (nM)'] = results_df['Predicted pKd/pIC50'].apply(lambda x: convert_affinity(x)[0])
                        results_df['Affinity (uM)'] = results_df['Predicted pKd/pIC50'].apply(lambda x: convert_affinity(x)[1])
                        results_df['Formatted Affinity'] = results_df['Predicted pKd/pIC50'].apply(format_affinity)

                        st.subheader("Results")
                        st.dataframe(results_df)

                        # Download button
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="Download Results as CSV",
                            data=csv,
                            file_name='prediction_results.csv',
                            mime='text/csv',
                        )

        except Exception as e:
            st.error(f"Error reading file: {e}")
    elif uploaded_file and not protein_sequence:
        st.warning("Please enter a target protein sequence.")


# Footer
st.markdown('<div class="footer">Created by Hasanul Mukit</div>', unsafe_allow_html=True)
