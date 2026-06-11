<p align="center">
  <img src="image/ribocg2all.jpg" width="400"/>
</p>


<p align="center">
  <a href="https://huggingface.co/ambrosehui/ribocg2all-cg2martini/tree/main">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-ribocg2all--cg2martini-orange"/>
  </a>
  &nbsp;
  <a href="https://huggingface.co/ambrosehui/ribocg2all-martini2aa/tree/main">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-ribocg2all--martini2aa-orange"/>
  </a>
  &nbsp;
  <a href="#">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Playground-blue"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Linux-x86__64-informational?logo=linux&logoColor=white"/>
  &nbsp;
  <img src="https://img.shields.io/badge/macOS-M--chip-informational?logo=apple&logoColor=white"/>
</p>

# ribocg2all
ribocg2all is a method for backmapping RNA/DNA structures — and protein–nucleic acid complexes — from Coarse-Grained models to All-Atom resolution. The pipeline is built around two modules: **CG2Martini** and **Martini2AA**. Inspired by previous studies, a low-resolution CG model is first converted to a Martini intermediate representation, which is then reconstructed into a full all-atom model by Martini2AA.

For protein–nucleic acid complexes, ribocg2all integrates with [cg2all](https://github.com/huhlim/cg2all) to handle the protein component, enabling end-to-end backmapping of mixed systems in a single command.

## How to use?
Pull this repository
```bash
git clone https://github.com/feiglab/ribocg2all.git
```
1. If you just want to run the script, please install require package.

**Linux (x86_64)**
```bash
cd ribocg2all
conda create --name ribocg2all python=3.10
conda activate ribocg2all
pip install -e .
```

**macOS (Apple M-chip, arm64)**
```bash
cd ribocg2all
conda create --name ribocg2all python=3.10
conda activate ribocg2all
# openmm and pdbfixer must be installed via conda on arm64
conda install -c conda-forge openmm pdbfixer
pip install -e .
```
2. Run inference with CLI
```bash
# Inference
ribocg2all --input "..." --output "..." --mode_na "..." --mode_prot "..." --mode_disorder --weights "..." --minimize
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
  --minimize            Run CHARMM energy minimisation after backmapping (default: disabled). Steps: 500 (disorder) / 100 (other).
```
3. Run inference with python package
 ```python
from ribocg2all import run_backmapping

run_backmapping(
    input="input.pdb",         # input path
    output="output/",          # output path
    mode_na="com",             # NA mode：martini, com, c4p, pc4pn, p, c3p
    mode_prot="ResidueBasedModel",  # prot mode: based on CG2All
    weights=None,              # weight path（~/.ribocg2all/weights）
    mode_disorder=False,       # disorder mode
    minimize=False,            # CHARMM energy minimisation
)
```
4. You also can run cookbook.ipynb.

## Citing
```json

```
