# HemePLM-Diffuse: Diffusion-based Protein-Ligand Trajectory Modeling

HemePLM-Diffuse is a minimal and interpretable deep learning pipeline that models **protein–ligand interactions** using SE(3)-invariant transformers and diffusion-based inpainting for missing ligand atom recovery. It also features cross-attention explainability (XAI) to highlight which protein atoms influence ligand conformation.

> This pipeline is demonstrated on the HEME–Rev-erbβ complex (PDB ID: 3CQV).

---

## Features
- Diffusion-based ligand **inpainting**
- **Trajectory transformer** with SE(3)-invariant blocks
- Cross-attention for **explainable AI**
- Gradio-based interactive **UI**
- Outputs RMSD plots, attention maps, and generated PDB files

---

## Installation

Create a virtual environment and install the dependencies:

```bash
git clone https://github.com/your-username/hemeplm-diffuse.git
cd hemeplm-diffuse
pip install -r requirements.txt
