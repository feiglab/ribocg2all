<p align="center">
  <img src="image/ribocg2all.jpg" width="400"/>
</p>

# ribocg2all
ribocg2all is a method backmapping RNA structure from Coarse-Grained model to All-Atom model. The ribocg2all is design two modules: CG2Martini and Martini2AA. Inspired by previous study, the low-resolution CG model will generate to martini model (intermediate model), and further use Martini2AA to convert into AA model.

## How to use?
Pull this repository
```bash
git clone https://github.com/feiglab/ribocg2all.git
```
1. If you just want to run the script, please install require package.
```bash
# enter ribocg2all
cd ribocg2all

# You can build conda env first
pip install -r requirements.txt
```
2. Download model checkpoint into ribocg2all/weights.
[🤗 Models on Hugging Face](https://huggingface.co/ambrosehui/ribocg2all_v1)<br>

3. run inference
```bash
# Inference
python backmapping.py 
```

## CG representation available
| CG representation | CG style | status |
| --- | --- | --- |
| O3' | one-bead | ✅ |
| C4' | one-bead | ✅ |
| YUP (P) | one-bead | ✅ |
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
