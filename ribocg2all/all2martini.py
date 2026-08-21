from torch.utils.data import DataLoader
import torch
import time
import numpy as np
import warnings
from scipy.spatial.distance import cdist
import traceback
warnings.filterwarnings("ignore")

from .models import DiT_FM, convert_legacy_attn_state_dict
from .dataloader import NucleotideDatasetPredictionCGFM
from .mapping import fix_duplicate_resids


def rebuild_martini(pred_, com_pos, mask, resname_key, segname_key, output_path="", device="cpu"):
    count = 1
    mask_real = (np.array(mask) * 7) + 6
    coords_list = []
    with open(output_path, "w") as f:
        for pred in pred_:
            com_pos_tensor = (com_pos).unsqueeze(1)
            translation = pred + com_pos_tensor.to(device)
            cg_coords = translation.reshape(-1, 3)
            resname_key_list = [str(item) for item in resname_key for _ in range(7)]
            segname_key_list = [str(item) for item in segname_key for _ in range(7)]
            types_list = ["BB1", "BB2", "BB3", "SC1", "SC2", "SC3", "SC4"] * translation.shape[0]
            resids_list = [item + 1 for item in range(translation.shape[0]) for _ in range(7)]

            mask_tensor = torch.ones(cg_coords.size(0), dtype=torch.bool)
            mask_tensor[mask_real] = False
            cg_coords_ = cg_coords[mask_tensor]
            resname_key_ = [x for i, x in enumerate(resname_key_list) if i not in mask_real]
            segname_key_ = [x for i, x in enumerate(segname_key_list) if i not in mask_real]
            types_ = [x for i, x in enumerate(types_list) if i not in mask_real]
            resids_ = [x for i, x in enumerate(resids_list) if i not in mask_real]

            f.write(f"MODEL        {count}\n")
            for i in range(len(resname_key_)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=i + 1,
                    name=types_[i],
                    resName=resname_key_[i],
                    chainID=segname_key_[i],
                    resSeq=resids_[i],
                    x=cg_coords_[i, 0],
                    y=cg_coords_[i, 1],
                    z=cg_coords_[i, 2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A",
                )
                f.write(line + "\n")
            f.write(f"TER\nENDMDL\n")
            count += 1
            coords_list.append(cg_coords_.numpy())

    return {
        "index": range(1, len(resname_key_) + 1),
        "name": types_,
        "resname": resname_key_,
        "resids": resids_,
        "coords": coords_list,
        "segids": segname_key_,
    }


def dm(coord_key):
    pos = np.array(coord_key)
    dist_matrix = cdist(pos, pos, metric="euclidean")
    return torch.from_numpy(dist_matrix).to(torch.float32)




class cg2martini:
    def __init__(
        self,
        model_path: str,
        mapping_style: str = "com",
        NA_type: str = "RNA",
        device: str = "cuda",
    ):
        if mapping_style in ("pc4pn", "spn3"):
            model = DiT_FM(coord_dim=30)
        else:
            model = DiT_FM()
        model.to(device)
        ckpt = torch.load(model_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        state_dict = convert_legacy_attn_state_dict(state_dict)
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model
        self.device = device
        self.mapping_style = mapping_style
        self.NA_type = NA_type

    @staticmethod
    def _detect_na_type(filename: str) -> str:
        """Return 'DNA' if any 2-char D-prefix residue (DA/DC/DG/DT) is found, else 'RNA'."""
        try:
            with open(filename) as f:
                for line in f:
                    if line.startswith(("ATOM  ", "HETATM")):
                        rn = line[17:20].strip()
                        if len(rn) == 2 and rn[0] == "D" and rn[1].isalpha():
                            return "DNA"
        except Exception:
            pass
        return "RNA"

    def inference(self, filename: str, output: str, n_steps=100, batch=1, temperature: float = 0.003):
        start_time = time.time()
        filename = fix_duplicate_resids(filename)
        # Auto-detect DNA vs RNA per file so that DA/DC/DG are not silently
        # converted to A/C/G when the model was initialized with NA_type="RNA".
        na_type = self._detect_na_type(filename) if self.NA_type == "RNA" else self.NA_type
        print(f"[all2martini] file={filename}  detected na_type={na_type}")
        time_steps = torch.linspace(0, 1.0, n_steps + 1).to(self.device)
        j = NucleotideDatasetPredictionCGFM(filename, self.mapping_style, na_type)
        data = j.__getitem__()
        mask_list = data["mask_list"]
        mask_list_valid = torch.where(mask_list == 1)[0]
        com_pos_valid = data["ref_pos"].to(self.device)
        com_pos_valid_norm = com_pos_valid - torch.mean(com_pos_valid, dim=0)
        if self.mapping_style in ("pc4pn", "spn3"):
            com_pos_valid_3p = data["ref_pos_3p"].to(self.device)
            com_pos_valid_3p_norm = com_pos_valid_3p - torch.mean(com_pos_valid, dim=0)
        resname_valid = data["ref_res"]
        segname_valid = data["ref_seg"]
        node_scale_valid = data["node_scale"].to(self.device)
        node_vector_valid = data["node_vector"].to(self.device)
        condition_feature = torch.cat([node_scale_valid, node_vector_valid.reshape(-1, 15)], dim=1).unsqueeze(0).repeat(batch, 1, 1)
        dm_feature = dm(com_pos_valid.cpu()).repeat(batch, 1, 1).to(self.device)

        x = (torch.randn_like(torch.zeros(batch, com_pos_valid.shape[0], 7, 3))).to(self.device) * temperature
        x += com_pos_valid_norm.unsqueeze(1).unsqueeze(0)

        with torch.no_grad():
            for i in range(n_steps):
                if self.mapping_style in ("pc4pn", "spn3"):
                    x = self.model.step(
                        torch.cat([com_pos_valid_3p_norm.unsqueeze(0).repeat(batch, 1, 1, 1), x], dim=2),
                        time_steps[i],
                        time_steps[i + 1],
                        condition_feature,
                        dccm=dm_feature,
                    )
                else:
                    x = self.model.step(
                        torch.cat([com_pos_valid_norm.unsqueeze(1).unsqueeze(0).repeat(batch, 1, 1, 1), x], dim=2),
                        time_steps[i],
                        time_steps[i + 1],
                        condition_feature,
                        dccm=dm_feature,
                    )

        x -= com_pos_valid_norm.unsqueeze(1).unsqueeze(0)
        martini_pos = rebuild_martini(x.cpu(), com_pos_valid, mask_list_valid, resname_valid, segname_valid, output_path=output)
        return martini_pos, {"inference": round(time.time() - start_time, 3)}
