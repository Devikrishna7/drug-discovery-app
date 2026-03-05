# 🧬 AI-Powered Computational Drug Discovery Platform

## 📌 Overview
This project implements an end-to-end computational drug discovery pipeline integrating:

- DrugGPT-based molecule generation
- Protein structure prediction (ESM Atlas API)
- RDKit molecular descriptor calculation
- PaDEL descriptor generation
- QSAR modeling using LightGBM
- Molecular clustering
- Docking score estimation
- 3D visualization using Plotly
- Streamlit-based interactive UI

---

## 🏗 Architecture

Protein Sequence → Structure Prediction → DrugGPT Molecule Generation → Descriptor Calculation → Clustering → QSAR Model → Bioactivity Prediction → Ranking → Visualization

---

## 🚀 Run the Application

```bash
pip install -r requirements.txt
streamlit run app.py