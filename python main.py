import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import os
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem
from Bio.PDB import PDBParser, PDBIO, Structure, Model, Chain, Residue, Atom
import collections.abc  # Fix numpy compatibility
import gradio as gr

# ----------------------- Tokenizer -----------------------

def extract_protein_ligand_from_pdb(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("3CQV", pdb_path)
    protein_coords = []
    heme_coords = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0].strip() == '':
                    if 'CA' in residue:
                        atom = residue['CA']
                        protein_coords.append(atom.coord)
                elif residue.resname.strip() == 'HEM':
                    for atom in residue:
                        heme_coords.append(atom.coord)
    return np.array(protein_coords, dtype=np.float32), np.array(heme_coords, dtype=np.float32)

# ----------------------- Model -----------------------

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(1, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, t):
        t = t.view(-1, 1).float()
        return self.linear2(F.silu(self.linear1(t)))

class SE3InvariantBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.final = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        h = self.linear(x)
        h = self.norm(h)
        h = self.mlp(h)
        return x + self.final(h)

class CrossAttention(nn.Module):
    def __init__(self, d_q, d_kv, d_out, heads=4):
        super().__init__()
        self.q_proj = nn.Linear(d_q, d_out)
        self.k_proj = nn.Linear(d_kv, d_out)
        self.v_proj = nn.Linear(d_kv, d_out)
        self.out_proj = nn.Linear(d_out, d_q)
        self.heads = heads
        self.d_head = d_out // heads
        self.scale = self.d_head ** -0.5
        self.attn_weights = None  # For XAI

    def forward(self, query, key, value):
        B, N, _ = query.shape
        q = self.q_proj(query).view(B, N, self.heads, self.d_head).transpose(1, 2)
        k = self.k_proj(key).view(B, -1, self.heads, self.d_head).transpose(1, 2)
        v = self.v_proj(value).view(B, -1, self.heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        self.attn_weights = attn.detach()
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, -1)
        return self.out_proj(out)

class DiffusionTrajectoryTransformer(nn.Module):
    def __init__(self, d_p, d_l, hidden_dim=128, depth=4):
        super().__init__()
        self.time_embed = TimeEmbedding(hidden_dim)
        self.time_proj_p = nn.Linear(hidden_dim, hidden_dim)
        self.time_proj_l = nn.Linear(hidden_dim, hidden_dim)
        self.protein_blocks = nn.ModuleList([SE3InvariantBlock(hidden_dim, hidden_dim) for _ in range(depth)])
        self.ligand_blocks = nn.ModuleList([SE3InvariantBlock(hidden_dim, hidden_dim) for _ in range(depth)])
        self.cross_blocks = nn.ModuleList([CrossAttention(hidden_dim, hidden_dim, hidden_dim) for _ in range(depth)])
        self.in_proj_protein = nn.Linear(d_p, hidden_dim)
        self.in_proj_ligand = nn.Linear(d_l, hidden_dim)
        self.out_proj_protein = nn.Linear(hidden_dim, d_p)
        self.out_proj_ligand = nn.Linear(hidden_dim, d_l)

    def forward(self, protein, ligand, time):
        t_embed = self.time_embed(time)[:, None, :]
        t_proj_p = self.time_proj_p(t_embed)
        t_proj_l = self.time_proj_l(t_embed)
        h_p = self.in_proj_protein(protein)
        h_l = self.in_proj_ligand(ligand)
        for pb, lb, cb in zip(self.protein_blocks, self.ligand_blocks, self.cross_blocks):
            h_p = pb(h_p + t_proj_p)
            h_l = lb(h_l + t_proj_l)
            h_p = h_p + cb(h_p, h_l, h_l)
        return self.out_proj_protein(h_p), self.out_proj_ligand(h_l)

# ----------------------- Utils -----------------------

def mask_ligand_atoms(ligand_tensor, num_mask=10):
    B, N, D = ligand_tensor.shape
    mask_indices = random.sample(range(N), num_mask)
    masked = ligand_tensor.clone()
    masked[:, mask_indices] = 0.0
    return masked, mask_indices

def rmsd(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()

def write_dummy_pdb(protein_coords, ligand_coords, file_path="output/hemeplm_out.pdb"):
    structure = Structure.Structure("HemePLM")
    model = Model.Model(0)
    chain_p = Chain.Chain("P")
    chain_l = Chain.Chain("L")
    for i, coord in enumerate(protein_coords):
        res = Residue.Residue((" ", i, " "), "ALA", " ")
        atom = Atom.Atom("CA", coord, 1.0, 1.0, " ", "CA", i, "C")
        res.add(atom)
        chain_p.add(res)
    for j, coord in enumerate(ligand_coords):
        res = Residue.Residue(("H_LIG", j, " "), "HEM", " ")
        atom = Atom.Atom("C", coord, 1.0, 1.0, " ", "C", j, "C")
        res.add(atom)
        chain_l.add(res)
    model.add(chain_p)
    model.add(chain_l)
    structure.add(model)
    io = PDBIO()
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    io.set_structure(structure)
    io.save(file_path)
    return file_path

def explain_attention(model):
    attn_map = model.cross_blocks[-1].attn_weights[0].mean(dim=0).detach().cpu().numpy()
    plt.figure(figsize=(5, 5))
    plt.imshow(attn_map, cmap='viridis')
    plt.title("Cross-Attention Heatmap")
    plt.xlabel("Ligand atoms")
    plt.ylabel("Protein atoms")
    plt.colorbar()
    path = "output/attention_map.png"
    plt.savefig(path)
    return path

# ----------------------- Gradio UI -----------------------

def run_pipeline(pdb_file):
    pdb_path = pdb_file.name
    protein_np, heme_np = extract_protein_ligand_from_pdb(pdb_path)
    prot = torch.tensor(protein_np, dtype=torch.float32).unsqueeze(0)
    lig = torch.tensor(heme_np, dtype=torch.float32).unsqueeze(0)
    model = DiffusionTrajectoryTransformer(d_p=3, d_l=3)

    time = torch.tensor([2])
    masked_lig, masked_indices = mask_ligand_atoms(lig, num_mask=10)
    _, inpainted_lig = model(prot, masked_lig, time)
    recovered = inpainted_lig[0, masked_indices]
    ground_truth = lig[0, masked_indices]
    recovery_rmsd = rmsd(recovered, ground_truth)

    errors = ((recovered - ground_truth)**2).sum(dim=1).sqrt().detach().numpy()
    plt.figure(figsize=(6, 4))
    plt.bar(range(len(masked_indices)), errors)
    plt.ylabel("RMSD (Å)")
    plt.xlabel("Masked Atom Index")
    plt.title("Inpainting RMSD per Atom")
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/inpainting_rmsd.png")

    out_p, out_l = model(prot, lig, time)
    pdb_out = write_dummy_pdb(out_p[0].detach().numpy(), out_l[0].detach().numpy())

    attn_plot = explain_attention(model)

    return (
        round(recovery_rmsd, 4),
        "output/inpainting_rmsd.png",
        "output/attention_map.png",
        pdb_out
    )

iface = gr.Interface(
    fn=run_pipeline,
    inputs=gr.File(label="Upload PDB File (.pdb)"),
    outputs=[
        gr.Number(label="Inpainting RMSD"),
        gr.Image(label="Inpainting RMSD Plot"),
        gr.Image(label="Attention Heatmap"),
        gr.File(label="Generated Output PDB")
    ],
    title="HemePLM-Diffuse Pipeline",
    description="Upload a PDB with HEME ligand (e.g., 3CQV) to see diffusion-based inpainting, trajectory modeling, and XAI explanation."
)

if __name__ == "__main__":
    iface.launch()
