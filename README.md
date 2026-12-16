<p align="center">
  <img src="image/ribocg2all.png" width="400"/>
</p>


<p align="center">
  <a href="https://huggingface.co/ambrosehui/ribocg2all/tree/main">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-ribocg2all-orange"/>
  </a>
</p>

# ribocg2all
ribocg2all is a method for backmapping RNA/DNA structures — and protein–nucleic acid complexes — from Coarse-Grained models to All-Atom resolution. The pipeline is built around two modules: **CG2Martini** and **Martini2AA**. Inspired by previous studies, a low-resolution CG model is first converted to a Martini intermediate representation, which is then reconstructed into a full all-atom model by Martini2AA.

For protein–nucleic acid complexes, ribocg2all integrates with [cg2all](https://github.com/huhlim/cg2all) to handle the protein component, enabling end-to-end backmapping of mixed systems in a single command.

## How to use?
Pull this repository
```bash
git clone https://github.com/feiglab/ribocg2all.git
```
1. If you just want to run the script, please install require package. Python 3.10 and 3.12 are supported; pick one.

`pip install -v .` installs torch 2.7.1 (CUDA 12.8 on Linux) and compiles dgl from source, because the prebuilt dgl wheels do not support Blackwell GPUs such as the RTX 50 series. It needs `git`, `g++` and `make`; in a conda environment the missing ones are installed automatically (on macOS the compiler comes from `xcode-select --install`). Also, the first install takes much longer than usual (`-v` shows the progress). dgl is built in `~/.ribocg2all/dgl` unless `DGL_SRC` is set.

### Python 3.10

**Linux (x86_64)**
```bash
cd ribocg2all
conda create --name ribocg2all python=3.10
conda activate ribocg2all
pip install -v .
```

**macOS (Apple M-chip, arm64)**
```bash
cd ribocg2all
conda create --name ribocg2all python=3.10
conda activate ribocg2all
# openmm and pdbfixer must be installed via conda on arm64
conda install -c conda-forge openmm pdbfixer
pip install -v .
```

### Python 3.12

**Linux (x86_64)**
```bash
cd ribocg2all
conda create --name ribocg2all_py312 python=3.12
conda activate ribocg2all_py312
pip install -v .
```

**macOS (Apple M-chip, arm64)**
```bash
cd ribocg2all
conda create --name ribocg2all_py312 python=3.12
conda activate ribocg2all_py312
# openmm and pdbfixer must be installed via conda on arm64
conda install -c conda-forge openmm pdbfixer
pip install -v .
```

2. Run inference with CLI
```bash
# Inference
ribocg2all --input "..." --output_path "..." --mode_na "..." --mode_prot "..." --mode_disorder --weights "..." --minimize
```
```bash
 --input INPUT         Input CG PDB file or directory
  --output_path OUTPUT_PATH
                        Output directory path
  --mode_na MODE_NA     CG style for nucleic acids (default: com). Choices: martini, com, c4p, pc4pn, p, c3p
  --mode_prot MODE_PROT
                        Coarse-grained representation to use (optional, default=ResidueBasedModel). CalphaBasedModel: CA-trace (atom
                        names should be 'CA'). ResidueBasedModel: Residue center-of-mass (atom names should be 'CA'). SidechainModel:
                        Sidechain center-of-mass (atom names should be 'SC'). CalphaCMModel: CA-trace + Residue center-of-mass (atom
                        names should be 'CA' and 'CM'). CalphaSCModel: CA-trace + Sidechain center-of-mass (atom names should be 'CA'
                        and 'SC'). BackboneModel: Model only with backbone atoms (N, CA, C). MainchainModel: Model only with mainchain
                        atoms (N, CA, C, O). Martini: Martini model. Martini3: Martini3 model. PRIMO: PRIMO model. Short aliases such
                        as CA, RES, BB, MC are also accepted.
  --weights WEIGHTS     Weights directory (default: ~/.ribocg2all/weights or $RIBOCG2ALL_WEIGHTS)
  --mode_disorder       Disorder mode for nucleic acids (default: False). When enabled, each chain is processed independently instead
                        of being concatenated into a single sequence. Same-length chains are batched in one forward pass; chains of
                        different lengths are processed one at a time.
  --minimize            Run CHARMM energy minimisation after backmapping (default: disabled). Steps: 1000 (disorder) / 100 (other).
```
**Example** — `example/` contains the same DNA structure (PDB 8TAA) in every supported CG style:
```bash
ribocg2all --input example/8TAA_com.pdb --output_path output/ --mode_na com --minimize
# other styles: 8TAA_c4p.pdb (c4p), 8TAA_c3p.pdb (c3p), 8TAA_p.pdb (p),
#               8TAA_pc4pn.pdb (pc4pn), 8TAA_martini.pdb (martini)
# --minimize runs CHARMM energy minimisation (recommended; also writes a .psf).
#   Drop it to get the raw backmapped structure.
```
Protein–nucleic acid complex with disordered chains (`--mode_disorder`):
```bash
ribocg2all --input example/cocomo2_0.pdb --output_path output/ --mode_na p --mode_prot CA --mode_disorder --minimize
```
On first use the model weights for the chosen mode are downloaded automatically (~0.5–1.4 GB per file) to `~/.ribocg2all/weights`.

3. Run inference with python package
 ```python
from ribocg2all import run_backmapping

run_backmapping(
    input="example/8TAA_com.pdb",  # input path
    output="output/",          # output path
    mode_na="com",             # NA mode：martini, com, c4p, pc4pn, p, c3p
    mode_prot="ResidueBasedModel",  # prot mode: based on CG2All
    weights=None,              # weight path（~/.ribocg2all/weights）
    mode_disorder=False,       # disorder mode
    minimize=True,             # CHARMM energy minimisation (recommended)
)
```
## Custom Training
Train a flow-matching model on your own PDB data with a custom single-bead-per-residue CG mapping. The CG bead position is picked directly from the all-atom structure by atom name (e.g. `C4'`, `P`, `C1'`, `N9`) via `trainer_custom.py`.

```bash
python trainer_custom.py --pdb-dir /path/to/pdbs --atom-name "C4'" --tag my_custom_run
```

All arguments:
```
--pdb-dir PDB_DIR       (required) Directory of all-atom PDB files to train on
--atom-name ATOM_NAME   (required) Atom name (MDAnalysis 'name' selection) picked per
                        residue as the CG bead position, e.g. "C4'", "P", "C1'"
--na-type {RNA,DNA}     Nucleic acid type (default: RNA)
--tag TAG               Label used for checkpoint filenames: best_<tag>.pth / last_<tag>.pth
                        (default: custom)
--epochs EPOCHS         Number of training epochs (default: 5)
--lr LR                 Learning rate (default: 1e-4)
--batch-repeat N        Number of random rotations per sample per step (default: 4)
--max-len N             Sequence length threshold for contiguous cropping (default: 1024)
--num-workers N         DataLoader worker processes (default: 0)
--device DEVICE         cuda / cpu (default: cuda)
--save-dir DIR          Checkpoint output directory (default: ./fm_weights_custom)
--resume PATH           Path to a .pth checkpoint to resume training from
--time-sampling {lognormal,uniform}
                        Time-step sampling distribution (default: lognormal)
--val-steps N           Euler integration steps for validation sampling (default: 100)
--grad-accum N          Gradient accumulation steps (default: 1)
--amp                   Enable automatic mixed precision (fp16) training
```

Notes:
- `--pdb-dir` must contain the PDB files directly (not recursively in subfolders).
- Every residue must contain an atom literally named `--atom-name`; a PDB where a residue is missing that atom is skipped (with a printed warning), not fatal to the whole run.
- `--device` accepts `cuda`, `mps` (Apple silicon) or `cpu`. `--amp` is CUDA-only.
- The dataset is split automatically 90% / 10% into train/valid (fixed seed) — no manual splitting or source-ratio weighting needed.

## Citing
If you use ribocg2all in your research, please cite:

> Wei-Han Hui, Giacomo Janson, and Michael Feig. "RiboCG2All: A Hierarchical Back-Mapping Framework for Nucleic Acid-Inclusive Biomolecular Systems via Flow-Matching."

```bibtex
@article{ribocg2all,
  title   = {RiboCG2All: A Hierarchical Back-Mapping Framework for Nucleic Acid-Inclusive Biomolecular Systems via Flow-Matching},
  author  = {Hui, Wei-Han and Janson, Giacomo and Feig, Michael},
  note    = {Department of Biochemistry and Molecular Biology, Michigan State University, East Lansing, Michigan 48824, United States of America},
}
```
