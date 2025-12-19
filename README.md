# RiboBack
RiboBack is a method backmapping RNA structure from Coarse-Grained model to All-Atom model. The RiboBack is design two modules: CG2Martini and Martini2AA. Inspired by previous study, the low-resolution CG model will generate to martini model (intermediate model), and further use Martini2AA to convert into AA model.

## How to use?
Pull this repository
```bash
git clone https://github.com/lp65082001/RiboBack.git
```
1. If you just want to run the script, please install require package.
```bash
# You can build conda env first
pip install -r requirements.txt

# Inference
python backmapping.py 
```

2. If you want to run with UI, please setup environment with docker.
```bash
# Build docker image
docker build -f Dockfile -t riboback:v1 .

# Run container 
docker run -it -p 8501:8501 --name=riboback riboback:v1
```

## CG representation acceptance
| CG representation | CG style | status |
| --- | --- | --- |
| YUP (P) | one-bead | ❌ |
| NAST (C3') | one-bead | ❌ |
| Heavy atoms (COM) | one-bead | ✅ |
| Vfold (P-C4'-N) | three-beads | ✅ |
| TIS Model (P-S-B) | three-beads | ❌ |
| Martini | 7-beads | ✅ |

## Inference time (simRNA dataset)
| method | task | device | inference time (s) |
| --- | --- | --- | ---|
| RiboBack | COM ➡️ AA | cpu | - |

## Citing
```json

```
