import time
import pandas as pd
import numpy as np
import streamlit as st
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

import os
import platform
import tempfile
import numpy as np

import mols2grid
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
import requests
import biotite.structure.io as bsio
import py3Dmol
from rdkit import Chem, ML
from rdkit.Chem import AllChem, Descriptors, Draw
from rdkit.ML.Descriptors import MoleculeDescriptors # type: ignore
from transformers import AutoTokenizer, GPT2LMHeadModel
from sklearn.cluster import AgglomerativeClustering
from rdkit.Chem import AllChem
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from rdkit import DataStructs


import subprocess
import lightgbm as lgb
import pickle
import os

# Ensure Java is available to padelpy
java_path = r"C:\Program Files\Microsoft\jdk-17.0.18.8-hotspot\bin"
if java_path not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{java_path};{os.environ.get('PATH', '')}"

from chembl_webresource_client.new_client import new_client
# Advanced Molecular Property Prediction
def fetch_protein_structure(sequence):
    """
    Fetch protein structure using ESM Atlas API
    
    Args:
        sequence (str): Protein amino acid sequence
    
    Returns:
        tuple: (pdb_string, plDDT_value, error_message)
    """
    if not sequence:
        return None, None, "Protein sequence cannot be empty."

    try:
        headers = {'Content-Type': 'application/x-www-form-urlencoded'}
        response = requests.post("https://api.esmatlas.com/foldSequence/v1/pdb/", headers=headers, data=sequence)

        if response.status_code == 200:
            pdb_string = response.content.decode('utf-8')

            # Save PDB to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdb") as temp_file:
                temp_file.write(pdb_string.encode())
                temp_file_path = temp_file.name

            # Calculate plDDT
            struct = bsio.load_structure(temp_file_path, extra_fields=["b_factor"])
            plDDT_value = round(struct.b_factor.mean(), 4)

            return pdb_string, plDDT_value, None
        else:
            return None, None, "Failed to fetch the protein structure. Please try again."

    except Exception as e:
        return None, None, f"An error occurred: {e}"

def visualize_protein_streamlit(pdb_string):
    """
    Visualize protein structure using py3Dmol in Streamlit
    
    Args:
        pdb_string (str): PDB format protein structure
    
    Returns:
        str: HTML representation of the protein visualization
    """
    view = py3Dmol.view(width=800, height=400)
    view.addModel(pdb_string, 'pdb')
    view.setStyle({'cartoon': {'color': 'spectrum'}})
    view.setBackgroundColor('white')
    view.zoomTo()
    return view._make_html()

def display_results(df_result, smiles_column, key):
    """
    Display results grid in Streamlit
    
    Args:
        df_result (pd.DataFrame): DataFrame with results
        smiles_column (str): Column containing SMILES
        key (str): Unique key for the display
    """
    clst_ui_clms = st.columns(2)
    subset_options = [c for c in df_result.columns if c != smiles_column] + ["img"]
    subset = clst_ui_clms[0].multiselect(
        "columns to show on grid",
        subset_options,
        default=["img"],
        key=f"{key}_subset",
    )
    tooltip = clst_ui_clms[1].multiselect(
        "Columns to show as tooltips",
        df_result.columns.tolist(),
        key=f"{key}_tooltip",
    )
    grid_clms = st.columns(2)
    n_cols = grid_clms[0].number_input(
        "Number of columns",
        min_value=1,
        max_value=20,
        value=6,
        key=f"{key}_n_cols",
    )
    n_rows = grid_clms[1].number_input(
        "Number of rows",
        min_value=1,
        max_value=10,
        value=3,
        key=f"{key}_n_rows",
    )

    raw_html = mols2grid.display(
        df_result,
        smiles_col=smiles_column,
        subset=subset,
        tooltip=tooltip,
        n_cols=n_cols,
        n_rows=n_rows,
    )._repr_html_()
    height = 600 if df_result.shape[0] > 16 else 400
    height = height + len(subset) * 10
    width = 165 * n_cols
    components.html(raw_html, width=width, height=height, scrolling=True)

def calculate_molecular_properties(smiles):
    """
    Calculate comprehensive molecular properties
    
    Args:
        smiles (str): SMILES representation of molecule
    
    Returns:
        dict: Molecular properties
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # Basic properties
    properties = {
        'Molecular Weight': Descriptors.ExactMolWt(mol),
        'LogP': Descriptors.MolLogP(mol),
        'Num H Donors': Descriptors.NumHDonors(mol),
        'Num H Acceptors': Descriptors.NumHAcceptors(mol),
        'Rotatable Bonds': Descriptors.NumRotatableBonds(mol),
        'Topological Polar Surface Area': Descriptors.TPSA(mol),
    }
    
    # Lipinski's Rule of Five
    mw_ok = properties['Molecular Weight'] < 500
    logp_ok = properties['LogP'] < 5
    h_donors_ok = properties['Num H Donors'] <= 5
    h_acceptors_ok = properties['Num H Acceptors'] <= 10
    
    properties['Lipinski Violations'] = (
        (not mw_ok) + (not logp_ok) + 
        (not h_donors_ok) + (not h_acceptors_ok)
    )
    properties['Passes Lipinski'] = properties['Lipinski Violations'] <= 1
    
    return properties

def generate_molecule_image(smiles, size=(300, 300)):
    """
    Generate 2D molecular structure image
    
    Args:
        smiles (str): SMILES representation of molecule
        size (tuple): Image dimensions
    
    Returns:
        image: RDKit molecular image
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    img = Draw.MolToImage(mol, size=size)
    return img

def cluster_molecules(smiles_list, threshold=0.5):
    """
    Cluster molecules based on structural similarity
    
    Args:
        smiles_list (list): List of SMILES
        threshold (float): Similarity threshold
    
    Returns:
        list: Cluster assignments
    """
    # Generate Morgan fingerprints
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    fingerprints = [AllChem.GetMorganFingerprintAsBitVect(mol, 2) for mol in mols]
    
    # Calculate pairwise similarities
    
    similarity_matrix = np.zeros((len(fingerprints), len(fingerprints)))
    for i in range(len(fingerprints)):
        for j in range(i, len(fingerprints)):
            similarity = DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
            similarity_matrix[i, j] = similarity
            similarity_matrix[j, i] = similarity
    
    # Use distance matrix and adjust clustering parameters
    from scipy.spatial.distance import squareform
    from scipy.cluster.hierarchy import linkage, fcluster
    
    # Convert similarity matrix to distance matrix
    distance_matrix = 1 - similarity_matrix
    condensed_dist = squareform(distance_matrix)
    
    # Perform hierarchical clustering
    Z = linkage(condensed_dist, method='complete')
    
    # Determine number of clusters based on threshold
    clusters = fcluster(Z, t=threshold, criterion='distance')
    
    return clusters - 1  # Adjust to zero-based indexing

def display_results(df_result, smiles_column, key):
    """
    Display results grid in Streamlit
    
    Args:
        df_result (pd.DataFrame): DataFrame with results
        smiles_column (str): Column containing SMILES
        key (str): Unique key for the display
    """
    clst_ui_clms = st.columns(2)
    subset_options = [c for c in df_result.columns if c != smiles_column] + ["img"]
    subset = clst_ui_clms[0].multiselect(
        "columns to show on grid",
        subset_options,
        default=["img"],
        key=f"{key}_subset",
    )
    tooltip = clst_ui_clms[1].multiselect(
        "Columns to show as tooltips",
        df_result.columns.tolist(),
        key=f"{key}_tooltip",
    )
    grid_clms = st.columns(2)
    n_cols = grid_clms[0].number_input(
        "Number of columns",
        min_value=1,
        max_value=20,
        value=6,
        key=f"{key}_n_cols",
    )
    n_rows = grid_clms[1].number_input(
        "Number of rows",
        min_value=1,
        max_value=10,
        value=3,
        key=f"{key}_n_rows",
    )

    raw_html = mols2grid.display(
        df_result,
        smiles_col=smiles_column,
        subset=subset,
        tooltip=tooltip,
        n_cols=n_cols,
        n_rows=n_rows,
    )._repr_html_()
    height = 600 if df_result.shape[0] > 16 else 400
    height = height + len(subset) * 10
    width = 165 * n_cols
    components.html(raw_html, width=width, height=height, scrolling=True)

def parse_fasta_file(file):
    """
    Parse uploaded FASTA file
    
    Args:
        file: Uploaded file
    
    Returns:
        str: Protein sequence
    """
    sequence = []

    for line in file:
        line = line.decode("utf-8").strip()
        if not line.startswith(">"):
            sequence.append(line)

    protein_sequence = "".join(sequence)
    return protein_sequence

def get_data():
    """
    Get protein sequence from file upload or text input
    """
    uploaded_file = st.file_uploader(
        "1: Upload a FASTA file",
        type=["fasta"],
        accept_multiple_files=False,
        key="fasta_file_uploader",
    )
    if uploaded_file is not None:
        st.session_state["protein_sequence"] = parse_fasta_file(uploaded_file)

    seq = st.text_area("2: Or input a protein amino acid sequence.", key="text")
    if seq:
        st.session_state["protein_sequence"] = (
            seq.strip().replace("\n", "").replace(" ", "")
        )

def get_configs():
    """
    Get configuration options for drug generation
    """
    with st.expander("Configurations"):
        clms = st.columns(2)
        clms[0].text_input("Ligand prompt", value="", key="ligand_prompt")
        clms[1].number_input(
            "Number of ligands to generate", value=50, key="num_generated"
        )
        clms = st.columns(2)
        clms[0].number_input("top_k", value=5, key="top_k")
        clms[1].number_input("top_p", value=0.6, key="top_p")
        clms = st.columns(2)
        clms[0].number_input(
            "batch_generated_size", value=32, key="batch_generated_size"
        )
        st.session_state["directly_gen"] = clms[1].checkbox("Directly generate", False)

def generate():
    """
    Enhanced drug generation with additional analysis
    """
    """
    Generate drug candidates using DrugGPT
    """
    total_start = time.time()
    
    if platform.system() == "Linux":
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # ===== DEBUG: Model Loading =====
    print(f"\n{'='*60}")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Starting drug generation workflow")
    print(f"{'='*60}")
    
    st.info("⏳ Loading DrugGPT tokenizer...")
    t0 = time.time()
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Loading tokenizer from 'liyuesen/druggpt'...")
    tokenizer = AutoTokenizer.from_pretrained("liyuesen/druggpt")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] ✅ Tokenizer loaded in {time.time()-t0:.2f}s")
    
    st.info("⏳ Loading DrugGPT model...")
    t0 = time.time()
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Loading model from 'liyuesen/druggpt'...")
    model = GPT2LMHeadModel.from_pretrained("liyuesen/druggpt")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] ✅ Model loaded in {time.time()-t0:.2f}s")

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] 🖥️  Device selected: {device}")
    if device.type == 'cuda':
        print(f"[DEBUG {time.strftime('%H:%M:%S')}]    GPU: {torch.cuda.get_device_name(0)}")
        print(f"[DEBUG {time.strftime('%H:%M:%S')}]    VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        st.success(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"[DEBUG {time.strftime('%H:%M:%S')}]    ⚠️  Running on CPU — this will be SLOW!")
        st.warning("⚠️ Running on CPU — generation will be slow. Install PyTorch with CUDA for GPU acceleration.")
    
    t0 = time.time()
    model.to(device)
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] ✅ Model moved to {device} in {time.time()-t0:.2f}s")

    # ===== DEBUG: Prompt Construction =====
    if st.session_state["directly_gen"]:
        prompt = "<|startoftext|><P>"
    elif st.session_state.get("protein_sequence") is not None:
        p_prompt = "<|startoftext|><P>" + st.session_state["protein_sequence"] + "<L>"
        l_prompt = "" + st.session_state["ligand_prompt"]
        prompt = p_prompt + l_prompt
    else:
        st.error("No protein sequence or ligand prompt provided.")
        return
    
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Prompt length: {len(prompt)} chars")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Prompt preview: {prompt[:100]}...")
    st.write(prompt)
    
    # Generate molecules
    generated = torch.tensor(tokenizer.encode(prompt)).unsqueeze(0)
    generated = generated.to(device)
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Input tensor shape: {generated.shape}, device: {generated.device}")

    batch_number = 0
    directly_gen_protein_list = []
    directly_gen_ligand_list = []
    generate_ligand_list = []
    generate_ikeys_list = []
    prog_bar = st.progress(0, text="")
    info_bar = st.empty()
    
    num_target = st.session_state["num_generated"]
    batch_size = st.session_state["batch_generated_size"]
    top_k = st.session_state["top_k"]
    top_p = st.session_state["top_p"]
    # Get eos_token_id for early stopping (SMILES are short, ~50 tokens, no need to generate 1024)
    eos_token_id = tokenizer.eos_token_id
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Generation config: num_target={num_target}, batch_size={batch_size}, top_k={top_k}, top_p={top_p}, max_new_tokens=256")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] eos_token_id={eos_token_id} (early stopping enabled)")
    
    # ===== DEBUG: Generation Loop =====
    generation_start = time.time()
    with torch.inference_mode():
      while len(generate_ikeys_list) < num_target:
        batch_number += 1
        info_bar.info(f"Batch {batch_number}: Generating ligand SMILES ...")
        
        print(f"\n[DEBUG {time.strftime('%H:%M:%S')}] --- Batch {batch_number} ---")
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] Calling model.generate() with {batch_size} sequences...")
        t_batch = time.time()
        
        sample_outputs = model.generate(
            generated,
            do_sample=True,
            top_k=top_k,
            max_new_tokens=256,
            top_p=top_p,
            num_return_sequences=batch_size,
            eos_token_id=eos_token_id,
            pad_token_id=eos_token_id,
        )
        
        batch_time = time.time() - t_batch
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] ✅ model.generate() completed in {batch_time:.2f}s")
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] Output shape: {sample_outputs.shape}")
        info_bar.info(f"Batch {batch_number}: model.generate() done in {batch_time:.1f}s. Decoding SMILES...")
        
        valid_count = 0
        invalid_count = 0
        duplicate_count = 0
        
        for idx, sample_output in enumerate(sample_outputs):
            generate_ligand = tokenizer.decode(
                sample_output, skip_special_tokens=True
            ).split("<L>")[1]
            try:
                mol = Chem.MolFromSmiles(generate_ligand)
                # generate inchi_key for the generated ligand
                inchi_key = Chem.inchi.MolToInchiKey(mol)
                if inchi_key not in generate_ikeys_list:
                    can_smiles = Chem.MolToSmiles(mol)
                    generate_ligand_list.append(can_smiles)
                    generate_ikeys_list.append(inchi_key)
                    valid_count += 1
                    if st.session_state["directly_gen"]:
                        directly_gen_protein_list.append(
                            tokenizer.decode(
                                sample_output, skip_special_tokens=True
                            ).split("<L>")[0]
                        )
                        directly_gen_ligand_list.append(can_smiles)
                else:
                    duplicate_count += 1
            except Exception as e:
                invalid_count += 1
                print(f"[DEBUG {time.strftime('%H:%M:%S')}]   ❌ Sample {idx}: Invalid SMILES - {e}")
        
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] Batch {batch_number} results: {valid_count} valid, {duplicate_count} duplicates, {invalid_count} invalid")
        
        n = len(generate_ikeys_list)
        N = num_target
        prog_bar.progress(
            min(n / N, 1.0), f"Generated {n}/{N} compounds ({100*n/N:.2f}%)"
        )
        info_bar.info(f"Batch {batch_number} done: {n}/{N} unique molecules so far (batch took {batch_time:.1f}s)")
        torch.cuda.empty_cache()
    
    gen_total_time = time.time() - generation_start
    print(f"\n[DEBUG {time.strftime('%H:%M:%S')}] ✅ Generation complete: {len(generate_ikeys_list)} molecules in {gen_total_time:.2f}s ({batch_number} batches)")
    info_bar.success(f"✅ Generation complete: {len(generate_ikeys_list)} molecules in {gen_total_time:.1f}s")
    
    st.session_state["ligands"] = pd.DataFrame(
        {"inchi_key": generate_ikeys_list, "smiles": generate_ligand_list}
    )
    
    # ===== DEBUG: Property Calculation =====
    print(f"\n[DEBUG {time.strftime('%H:%M:%S')}] Calculating molecular properties...")
    info_bar.info("Calculating molecular properties...")
    t0 = time.time()
    
    ligands_df = st.session_state["ligands"]
    properties = []
    molecule_images = []
    
    for i, smiles in enumerate(ligands_df['smiles']):
        mol_properties = calculate_molecular_properties(smiles)
        properties.append(mol_properties)
        molecule_images.append(generate_molecule_image(smiles))
        if (i + 1) % 10 == 0:
            print(f"[DEBUG {time.strftime('%H:%M:%S')}]   Properties calculated for {i+1}/{len(ligands_df)} molecules")
    
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] ✅ Property calculation done in {time.time()-t0:.2f}s")
    
    # Add properties to DataFrame
    for prop_name in properties[0].keys():
        ligands_df[prop_name] = [p[prop_name] for p in properties]
    
    # Add molecule images
    ligands_df['img'] = molecule_images
    
    # ===== DEBUG: Clustering =====
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] Clustering molecules...")
    info_bar.info("Clustering molecules...")
    t0 = time.time()
    ligands_df['Cluster'] = cluster_molecules(ligands_df['smiles'])
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] ✅ Clustering done in {time.time()-t0:.2f}s")
    
    st.session_state["ligands"] = ligands_df
    
    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] 🏁 TOTAL WORKFLOW TIME: {total_time:.2f}s")
    print(f"{'='*60}")
    info_bar.success(f"🏁 Done! Total time: {total_time:.1f}s")

# Function to load bioactivity prediction model
def load_bioactivity_model(model_path):
    """
    Load the pre-trained bioactivity prediction model
    
    Args:
        model_path (str): Path to the saved model file
    
    Returns:
        model: Loaded prediction model
    """
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Function to parse CHEMBL IDs from input file
def parse_chembl_file(file):
    """
    Parse uploaded file containing CHEMBL IDs
    
    Args:
        file: Uploaded file object
    
    Returns:
        list: List of CHEMBL IDs
    """
    chembl_ids = []
    for line in file:
        chembl_id = line.decode("utf-8").strip()
        if chembl_id:
            chembl_ids.append(chembl_id)
    return chembl_ids

# Function to calculate molecular descriptors for bioactivity prediction
def calculate_descriptors(smiles):
    """
    Calculate molecular descriptors for bioactivity prediction
    
    Args:
        smiles (str): SMILES representation of molecule
    
    Returns:
        list: List of calculated descriptors
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # Calculate Morgan fingerprint
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    features = np.zeros((1,))
    DataStructs.ConvertToNumpyArray(fp, features)
    
    # Add additional descriptors if needed
    additional_descriptors = [
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.MolWt(mol)
    ]
    
    # Combine fingerprint and additional descriptors
    combined_features = np.append(features, additional_descriptors)
    
    return combined_features

# Function to predict bioactivity
def predict_bioactivity(smiles_list):
    """
    Predict bioactivity for a list of molecules
    
    Args:
        compound_name (str): Name of the compound (for model path)
        smiles_list (list): List of SMILES strings
    
    Returns:
        DataFrame: Predictions with SMILES and IC50 values
    """
    # Set up paths
    filepath = f'models'
    
    # Calculate descriptors
    df = calculate_descriptors_padel(smiles_list)
    print("calculate_descriptors_padel--------->", calculate_descriptors_padel)
    if df is None or df.empty:
        return pd.DataFrame()
    
    # Load selected features
    features = pickle.load(open(f"{filepath}/selected_features.pkl", "rb"))
    
    # Filter to use only selected features
    df = df[features]
    
    # Load model (using existing RandomForest model instead of missing LightGBM txt file)
    import joblib
    try:
        model = joblib.load('bioactivity_model.pkl')
    except Exception as e:
        st.error(f"Failed to load bioactivity model: {e}")
        return pd.DataFrame()
    
    # Make predictions
    y_predicted = model.predict(df)
    
    # Convert predictions to IC50 values in nM
    ic50_values = [pow(10, -value) * 1000000000 for value in y_predicted]
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'SMILES': smiles_list,
        'Predicted IC50 (nM)': ic50_values
    })
    
    return results_df

# Function to generate and download CSV with predictions
def generate_prediction_csv(df):
    """
    Generate a downloadable CSV with predictions
    
    Args:
        df (pd.DataFrame): DataFrame with predictions
    
    Returns:
        str: CSV string
    """
    csv = df.to_csv(index=False)
    return csv

def calculate_descriptors_padel(smiles_list, temp_dir=None):
    """
    Calculate descriptors using PaDEL software via padelpy Python wrapper
    
    Args:
        smiles_list (list): List of SMILES strings
        temp_dir (str): Directory for temporary files
    
    Returns:
        DataFrame: Calculated descriptors
    """
    from padelpy import padeldescriptor
    
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp()
    
    # Create a temporary SMILES file
    filename = os.path.join(temp_dir, 'compounds.smi')
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] PaDEL: Writing {len(smiles_list)} SMILES to {filename}")
    
    # Write SMILES to file
    with open(filename, 'w') as f:
        for i, smiles in enumerate(smiles_list):
            f.write(f"{smiles}\tmol_{i}\n")
    
    # Run PaDEL via padelpy
    output_file = os.path.join(temp_dir, 'descriptors_output.csv')
    print(f"[DEBUG {time.strftime('%H:%M:%S')}] PaDEL: Computing descriptors (this may take a while)...")
    
    try:
        t0 = time.time()
        padeldescriptor(
            mol_dir=filename,
            d_file=output_file,
            fingerprints=True,
            descriptortypes=None,
            detectaromaticity=True,
            standardizenitro=True,
            removesalt=True,
            log=False,
        )
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] PaDEL: Descriptors computed in {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] PaDEL ERROR: {e}")
        st.error(f"PaDEL descriptor calculation failed: {e}")
        return None
    
    # Read descriptors
    if os.path.exists(output_file):
        df = pd.read_csv(output_file)
        if 'Name' in df.columns:
            df = df.drop(columns=['Name'])
        
        print(f"[DEBUG {time.strftime('%H:%M:%S')}] PaDEL: Generated {df.shape[1]} descriptors for {df.shape[0]} molecules")
        
        # Clean up
        os.remove(filename)
        os.remove(output_file)
        
        return df
    else:
        st.error("Failed to generate descriptors — output file not created")
        return None
# Add these functions to the main.py file
def main():
    """
    Enhanced main application with bioactivity prediction
    """
    st.set_page_config(layout="wide")
    st.header("Drug Candidate Prediction")
    st.subheader("Advanced Drug Candidate Generation Platform")
    
    # Add sidebar for advanced configurations
    st.sidebar.header("Advanced Options")
    
    # Bioactivity Prediction Section in sidebar
    st.sidebar.subheader("Bioactivity Prediction")
    
    # Upload model file
    model_file = st.sidebar.file_uploader(
        "Upload bioactivity prediction model (.joblib or .pkl)",
        type=["joblib", "pkl"]
    )
    
    # Upload CHEMBL IDs file
    chembl_file = st.sidebar.file_uploader(
        "Upload CHEMBL IDs (.txt)",
        type=["txt"]
    )
    
    # Rest of the sidebar configuration
    st.sidebar.subheader("Molecular Property Filters")
    max_mol_weight = st.sidebar.slider(
        "Max Molecular Weight", 
        min_value=100, 
        max_value=800, 
        value=500
    )
    max_logp = st.sidebar.slider(
        "Max LogP", 
        min_value=0.0, 
        max_value=10.0, 
        value=5.0
    )
    max_h_donors = st.sidebar.slider(
        "Max H Donors", 
        min_value=0, 
        max_value=10, 
        value=5
    )
    
    # Existing methods
    get_data()
    get_configs()
    
    # Protein structure prediction section
    if st.session_state.get("protein_sequence"):
        st.subheader("Protein Structure Prediction")
        if st.button("Predict Protein Structure"):
            with st.spinner("Generating protein structure..."):
                pdb_string, plDDT_value, error_message = fetch_protein_structure(st.session_state["protein_sequence"])
                
                if error_message:
                    st.error(error_message)
                else:
                    st.success(f"Protein structure generated successfully!")
                    st.write(f"Predicted plDDT Value: {plDDT_value}")
                    
                    # Protein visualization
                    st.subheader("Protein Structure Visualization")
                    protein_html = visualize_protein_streamlit(pdb_string)
                    components.html(protein_html, width=800, height=400)

    # Drug generation with advanced analysis
    if st.button("Generate Advanced Drug Candidates"):
        generate()
        
        # Display additional analysis
        if st.session_state.get("ligands") is not None:
            # Property distribution charts
            st.subheader("Molecular Property Distribution")
            property_cols = st.columns(3)
            
            # Example property visualizations
            properties_to_plot = [
                'Molecular Weight', 
                'LogP', 
                'Topological Polar Surface Area'
            ]
            
            for i, prop in enumerate(properties_to_plot):
                with property_cols[i]:
                    st.bar_chart(st.session_state["ligands"][prop])
            
            # Clustering results
            st.subheader("Molecule Clustering")
            cluster_counts = st.session_state["ligands"]['Cluster'].value_counts()
            st.bar_chart(cluster_counts)

    if st.session_state.get("ligands") is not None:
            display_results(
                st.session_state["ligands"].copy(), 
                smiles_column="smiles", 
                key="results"
            )

    # New bioactivity prediction section
    if chembl_file is not None:
        st.subheader("Bioactivity Prediction")
        chembl_ids = parse_chembl_file(chembl_file)
        st.write(f"Loaded {len(chembl_ids)} CHEMBL IDs")
        
        if model_file is not None:
            # Save model to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.joblib') as temp_file:
                temp_file.write(model_file.getvalue())
                model_path = temp_file.name
            
            # Load model
            model = load_bioactivity_model(model_path)
            
            if model is not None:
                st.success("Model loaded successfully!")
                
                # Predict bioactivity when button is clicked
                if st.button("Predict Bioactivity"):
                    # If we have generated molecules, use them
                    if st.session_state.get("ligands") is not None:
                        with st.spinner("Predicting bioactivity..."):
                            # Get SMILES from generated molecules
                            smiles_list = st.session_state["ligands"]["smiles"].tolist()
                            
                            # Predict bioactivity
                            df_predictions = predict_bioactivity(smiles_list)
                            print("df_predictions--------->", df_predictions)
                            if not df_predictions.empty:
                                # Merge with existing dataframe
                                st.session_state["ligands"] = st.session_state["ligands"].merge(
                                    df_predictions,
                                    left_on="smiles",
                                    right_on="SMILES",
                                    how="left"
                                ).drop(columns=["SMILES"])
                                
                                # Sort by bioactivity (assuming lower IC50 is better)
                                sorted_df = st.session_state["ligands"].sort_values("Predicted IC50 (nM)")
                                
                                # Display results
                                st.subheader("Molecules Sorted by Predicted IC50")
                                st.dataframe(sorted_df[["smiles", "Predicted IC50 (nM)", "Molecular Weight", "LogP"]])
                                
                                # Generate CSV
                                csv = sorted_df.to_csv(index=False)
                                
                                # Download button
                                st.download_button(
                                    label="Download Predictions as CSV",
                                    data=csv,
                                    file_name="bioactivity_predictions.csv",
                                    mime="text/csv"
                                )
                            else:
                                st.error("Failed to generate predictions. Check PaDEL installation.")
                    else:
                        st.warning("Please generate molecules first!")
if __name__ == "__main__":
    main()