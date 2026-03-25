import time
import pandas as pd
import numpy as np
import streamlit as st
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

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

from meeko import MoleculePreparation
import plotly.express as px
import plotly.graph_objects as go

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
    new_seq = None
    if uploaded_file is not None:
        new_seq = parse_fasta_file(uploaded_file)

    seq = st.text_area("2: Or input a protein amino acid sequence.", key="text")
    if seq:
        new_seq = seq.strip().replace("\n", "").replace(" ", "")
        
    if new_seq:
        if st.session_state.get("protein_sequence") != new_seq:
            # Clear downstream data so it doesn't linger for the new sequence
            for key in ["protein_3d_done", "protein_pdb", "protein_plddt", "ligands", "docking_done", "docking_res", "docking_ligand"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state["protein_sequence"] = new_seq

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
def predict_bioactivity(smiles_list, model_path):
    """
    Predict bioactivity for a list of molecules
    
    Args:
        smiles_list (list): List of SMILES strings
        model_path (str): Path to the uploaded unified model/features pickle
    
    Returns:
        DataFrame: Predictions with SMILES and IC50 values
    """
    # Calculate exact descriptors used to train the model
    def calculate_model_features(smiles):
        from rdkit.Chem import Descriptors, rdMolDescriptors, GraphDescriptors, AllChem
        import rdkit.Chem.rdmolops as rdmolops
        data = []
        for s in smiles:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                feat = {f: 0 for f in ['MW', 'LogP', 'HBD', 'HBA', 'TPSA', 'RotBonds', 'AromaticRings', 'HeavyAtoms', 'Complexity', 'Charge']}
                for i in range(1024): feat[f"Morgan_{i}"] = 0
                data.append(feat)
                continue
            try: complexity = GraphDescriptors.BertzCT(mol)
            except: complexity = 0.0
            
            feat_dict = {
                'MW': Descriptors.MolWt(mol),
                'LogP': Descriptors.MolLogP(mol),
                'HBD': rdMolDescriptors.CalcNumHBD(mol),
                'HBA': rdMolDescriptors.CalcNumHBA(mol),
                'TPSA': Descriptors.TPSA(mol),
                'RotBonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
                'AromaticRings': rdMolDescriptors.CalcNumAromaticRings(mol),
                'HeavyAtoms': mol.GetNumHeavyAtoms(),
                'Complexity': complexity,
                'Charge': rdmolops.GetFormalCharge(mol)
            }
            
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            for i, bit in enumerate(fp):
                feat_dict[f"Morgan_{i}"] = bit
                
            data.append(feat_dict)
        return pd.DataFrame(data)

    df = calculate_model_features(smiles_list)

    if df.empty:
        return pd.DataFrame()
    
    # Load unified pipeline
    import joblib
    try:
        pipeline = joblib.load(model_path)
        # Check if it's the unified dict or an old model
        if isinstance(pipeline, dict) and 'model' in pipeline and 'features' in pipeline:
            model = pipeline['model']
            features = pipeline['features']
        else:
            st.error("Invalid model format! Please retrain the model to generate the unified bioactivity_model.pkl.")
            return pd.DataFrame()
    except Exception as e:
        st.error(f"Failed to load the uploaded model pipeline: {e}")
        return pd.DataFrame()
    
    # Filter to use only selected features (to ensure exact order)
    try:
        X = df[features]
    except KeyError as e:
        st.error(f"Missing required descriptors: {e}")
        return pd.DataFrame()
    
    # Make predictions
    y_predicted = model.predict(X)
    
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

def get_pdb_center_and_size(pdb_string):
    coords = []
    for line in pdb_string.split('\n'):
        if line.startswith('ATOM') or line.startswith('HETATM'):
            try:
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
                coords.append([x, y, z])
            except ValueError:
                pass
    if not coords:
        return [0, 0, 0], [20, 20, 20]
    coords = np.array(coords)
    center = coords.mean(axis=0)
    # Cap the search box to a faster 15x15x15 Angstrom volume to simulate targeted local docking
    size = np.array([15.0, 15.0, 15.0])
    return center.tolist(), size.tolist()

def prepare_receptor_pdbqt(pdb_string):
    lines = []
    for line in pdb_string.split('\n'):
        if line.startswith('ATOM') or line.startswith('HETATM'):
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:16].strip()[0]
            ad_type = element
            if element == 'C': ad_type = 'C'
            elif element == 'N': ad_type = 'N'
            elif element == 'O': ad_type = 'OA'
            elif element == 'S': ad_type = 'SA'
            elif element == 'H': ad_type = 'HD'
            elif element == 'P': ad_type = 'P'
            pdbqt_line = f"{line[:66]:<66}    +0.000 {ad_type:<2}"
            lines.append(pdbqt_line)
    return "\n".join(lines)

def run_vina_docking(receptor_pdb_string, ligand_smiles):
    temp_dir = tempfile.mkdtemp()
    receptor_path = os.path.join(temp_dir, 'receptor.pdbqt')
    ligand_path = os.path.join(temp_dir, 'ligand.pdbqt')
    out_path = os.path.join(temp_dir, 'out.pdbqt')
    
    # 1. Prepare Receptor
    receptor_pdbqt = prepare_receptor_pdbqt(receptor_pdb_string)
    with open(receptor_path, 'w') as f:
        f.write(receptor_pdbqt)
    center, size = get_pdb_center_and_size(receptor_pdb_string)
    
    # 2. Prepare Ligand (RDKit -> 3D -> Meeko)
    mol = Chem.MolFromSmiles(ligand_smiles)
    if mol is None:
        return None, "Invalid ligand SMILES"
    mol = Chem.AddHs(mol)
    res = AllChem.EmbedMolecule(mol, randomSeed=42)
    if res == -1:
        # Fallback for difficult molecules
        res = AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True, maxAttempts=100)
        if res == -1:
            return None, "RDKit failed to generate 3D coordinates for this ligand."
    
    try:
        # Limit max iterations so optimization doesn't hang on massive molecules
        AllChem.MMFFOptimizeMolecule(mol, maxIters=50)
    except ValueError:
        pass # Optimization failed, but we still have an embedded conformer
    
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preparator = MoleculePreparation()
            preparator.prepare(mol)
            pdbqt_string = preparator.write_pdbqt_string()
            
        with open(ligand_path, 'w') as f:
            f.write(pdbqt_string)
    except Exception as e:
        return None, f"Ligand preparation failed: {e}"
        
    # 3. Run Vina
    vina_exe = os.path.abspath('vina.exe')
    if not os.path.exists(vina_exe):
        return None, "vina.exe not found in the directory. Please download it."
        
    cmd = [
        vina_exe,
        '--receptor', receptor_path,
        '--ligand', ligand_path,
        '--out', out_path,
        '--center_x', str(center[0]),
        '--center_y', str(center[1]),
        '--center_z', str(center[2]),
        '--size_x', str(size[0]),
        '--size_y', str(size[1]),
        '--size_z', str(size[2]),
        '--exhaustiveness', '1',
        '--num_modes', '1',
        '--cpu', str(max(1, os.cpu_count() - 1))
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        return None, f"Vina failed: {e.stderr}"
    
    # Parse output affinities
    if os.path.exists(out_path):
        with open(out_path, 'r') as f:
            out_pdbqt = f.read()
            best_affinity = None
            for line in out_pdbqt.split('\n'):
                if line.startswith('REMARK VINA RESULT:'):
                    best_affinity = float(line.split()[3])
                    break
            return {"affinity": best_affinity, "pose": out_pdbqt}, None
    else:
        return None, "Vina didn't produce an output file."

def visualize_docking_pose(receptor_pdb_string, pose_pdbqt_string):
    view = py3Dmol.view(width=800, height=500)
    view.addModel(receptor_pdb_string, 'pdb')
    view.setStyle({'model': 0}, {'cartoon': {'color': 'spectrum'}})
    view.addSurface(py3Dmol.VDW, {'opacity': 0.6, 'color': 'lightblue'}, {'model': 0})
    view.addModel(pose_pdbqt_string, 'pdbqt')
    view.setStyle({'model': 1}, {'stick': {'colorscheme': 'magentaCarbon', 'radius': 0.2}})
    view.zoomTo({'model': 1})
    return view._make_html()

# Add these functions to the main.py file
def main():
    """
    Enhanced main application with bioactivity prediction
    """
    st.set_page_config(layout="wide")
    
    # App Name and Logo in Sidebar
    st.sidebar.title("💊 DrugPred.")
    st.sidebar.markdown("---")

    st.header("Drug Candidate Prediction")
    st.subheader("Advanced Drug Candidate Generation Platform")
    
    # Theme Settings (Top Left Side)
    import os
    
    # Force initialize the theme config on first start so it always matches the symbol
    if not os.path.exists(".streamlit/config.toml"):
        os.makedirs(".streamlit", exist_ok=True)
        with open(".streamlit/config.toml", "w") as f:
            f.write('[theme]\nbase="dark"\n')
        st.rerun()
        
    current_theme = "light"
    with open(".streamlit/config.toml", "r") as f:
        if 'base="dark"' in f.read():
            current_theme = "dark"
            
    is_dark = current_theme == "dark"
    # If app is in dark mode, display 🌙. If light mode, display 🌞.
    symbol = "🌙" if is_dark else "🌞"
    if st.sidebar.button(symbol):
        new_theme = "light" if is_dark else "dark"
        os.makedirs(".streamlit", exist_ok=True)
        with open(".streamlit/config.toml", "w") as f:
            f.write(f'[theme]\nbase="{new_theme}"\n')
        st.rerun()
        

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
    
    # Create Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🧬 1. Protein Seq", 
        "👁️ 2. Protein 3D", 
        "💊 3. Gen Ligands", 
        "🎯 4. Bioactivity", 
        "🧩 5. Docking", 
        "📊 6. Analysis"
    ])

    with tab1:
        st.subheader("1. Input Protein Sequence")
        get_data()

    with tab3:
        st.subheader("3. Ligand Generation Configurations")
        get_configs()
    
    with tab2:
        # Protein structure prediction section
        if st.session_state.get("protein_sequence"):
            st.subheader("2. Protein Structure Prediction")
            if st.button("Predict Protein Structure"):
                with st.spinner("Generating protein structure..."):
                    pdb_string, plDDT_value, error_message = fetch_protein_structure(st.session_state["protein_sequence"])
                    
                    if error_message:
                        st.error(error_message)
                    else:
                        st.session_state["protein_pdb"] = pdb_string
                        st.session_state["protein_plddt"] = plDDT_value
                        st.session_state["protein_3d_done"] = True
                        
            if st.session_state.get("protein_3d_done"):
                st.success(f"Protein structure generated successfully!")
                st.write(f"Predicted plDDT Value: {st.session_state.get('protein_plddt')}")
                
                # Protein visualization
                st.subheader("Protein Structure Visualization")
                protein_html = visualize_protein_streamlit(st.session_state.get("protein_pdb"))
                components.html(protein_html, width=800, height=400)
        else:
            st.info("Please input a protein sequence in Tab 1 first.")

    with tab3:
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
                        prop_data = st.session_state["ligands"][prop].copy()
                        if isinstance(prop_data, pd.Series):
                            prop_data.index.name = "Molecule Index"
                            prop_data.name = prop
                        st.bar_chart(prop_data)
                
                # Clustering results
                st.subheader("Molecule Clustering")
                cluster_counts = st.session_state["ligands"]['Cluster'].value_counts()
                cluster_counts.index.name = "Cluster ID"
                cluster_counts.name = "Number of Molecules"
                st.bar_chart(cluster_counts)

        if st.session_state.get("ligands") is not None:
                display_results(
                    st.session_state["ligands"].copy(), 
                    smiles_column="smiles", 
                    key="results"
                )

    with tab4:
        # New bioactivity prediction section
        st.subheader("4. Bioactivity Prediction")
        
        has_predictions = st.session_state.get("ligands") is not None and "Predicted IC50 (nM)" in st.session_state["ligands"].columns

        if chembl_file is not None and model_file is not None:
            chembl_ids = parse_chembl_file(chembl_file)
            st.write(f"Loaded {len(chembl_ids)} CHEMBL IDs")
            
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
                            df_predictions = predict_bioactivity(smiles_list, model_path)
                            print("df_predictions--------->", df_predictions)
                            if not df_predictions.empty:
                                # Merge with existing dataframe
                                st.session_state["ligands"] = st.session_state["ligands"].merge(
                                    df_predictions,
                                    left_on="smiles",
                                    right_on="SMILES",
                                    how="left"
                                ).drop(columns=["SMILES"])
                                has_predictions = True
                            else:
                                st.error("Failed to generate predictions. Check PaDEL installation.")
                    else:
                        st.warning("Please generate molecules first!")
        elif not has_predictions:
            st.info("Upload CHEMBL IDs file and Bioactivity Model in sidebar to enable Bioactivity Prediction.")

        # Render unconditionally if predictions exist in session state
        if has_predictions:
            sorted_df = st.session_state["ligands"].sort_values("Predicted IC50 (nM)")
            
            # Display results
            st.subheader("Molecules Sorted by Predicted IC50")
            st.dataframe(sorted_df[["smiles", "Predicted IC50 (nM)", "Molecular Weight", "LogP"]])
            
            # Add distribution graph for IC50
            st.subheader("Distribution of Predicted IC50")
            fig_ic50 = px.histogram(
                sorted_df, 
                x="Predicted IC50 (nM)",
                nbins=15,
                title="Bioactivity Distribution",
                color_discrete_sequence=["#2E86C1"]
            )
            fig_ic50.update_layout(
                xaxis_title="Predicted IC50 (nM)",
                yaxis_title="Number of Molecules",
                bargap=0.1,
                template="plotly_white"
            )
            st.plotly_chart(fig_ic50)
            
            # Generate CSV
            csv = sorted_df.to_csv(index=False)
            
            # Download button
            st.download_button(
                label="Download Predictions as CSV",
                data=csv,
                file_name="bioactivity_predictions.csv",
                mime="text/csv"
            )

    with tab5:
        # Molecular Docking Section
        st.subheader("5. Molecular Docking (AutoDock Vina)")
        if st.session_state.get("protein_sequence") and st.session_state.get("ligands") is not None:
            ligand_smiles = st.selectbox("Select a generated ligand to dock:", st.session_state["ligands"]["smiles"])
            if st.button("Run Docking Simulation"):
                with st.spinner("Preparing receptor and ligand, then running Vina..."):
                    if not st.session_state.get("protein_pdb"):
                        pdb_string, plDDT, err = fetch_protein_structure(st.session_state["protein_sequence"])
                        if err:
                            st.error(err)
                            pdb_string = None
                        else:
                            st.session_state["protein_pdb"] = pdb_string
                            st.session_state["protein_plddt"] = plDDT
                            st.session_state["protein_3d_done"] = True
                    else:
                        pdb_string = st.session_state.get("protein_pdb")

                    if pdb_string:
                        res, dock_err = run_vina_docking(pdb_string, ligand_smiles)
                        if dock_err:
                            st.error(f"Docking Error: {dock_err}")
                        else:
                            st.session_state["docking_res"] = res
                            st.session_state["docking_done"] = True
                            st.session_state["docking_ligand"] = ligand_smiles

            if st.session_state.get("docking_done") and st.session_state.get("docking_res"):
                res = st.session_state["docking_res"]
                st.success(f"Docking completed for {st.session_state.get('docking_ligand')}! Best Binding Affinity: {res['affinity']} kcal/mol")
                st.subheader("3D Docking Visualization")
                pdb_string = st.session_state.get("protein_pdb")
                if pdb_string:
                    html_viz = visualize_docking_pose(pdb_string, res['pose'])
                    components.html(html_viz, width=800, height=500, scrolling=False)
        else:
            st.info("Input a protein sequence and generate ligands first to perform docking.")
            
    with tab6:
        # Plotly Data Analysis Section
        st.subheader("6. Data Analysis (Interactive Plots)")
        if st.session_state.get("ligands") is not None and "Predicted IC50 (nM)" in st.session_state["ligands"].columns:
            df = st.session_state["ligands"]
            
            fig1 = px.scatter(df, x='LogP', y='Molecular Weight', color='Predicted IC50 (nM)',
                              hover_data=['smiles'], title='Molecular Weight vs LogP (colored by IC50)')
            st.plotly_chart(fig1, use_container_width=True)
            
            fig2 = px.histogram(df, x='Predicted IC50 (nM)', title='Distribution of Predicted IC50')
            st.plotly_chart(fig2, use_container_width=True)
            
            if 'Cluster' in df.columns:
                fig3 = px.box(df, x='Cluster', y='Predicted IC50 (nM)', title='Bioactivity across Different Clusters')
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Predict bioactivity first to view interactive plots.")

if __name__ == "__main__":
    main()