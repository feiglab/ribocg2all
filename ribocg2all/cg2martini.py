# from package
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
import torch.nn as nn
import torch
import time
import numpy as np
from collections import Counter
import warnings
import gc
import traceback
warnings.filterwarnings("ignore")

# custom function
from ribocg2all.models import cg2martini, cg2martini_tri
from ribocg2all.dataloader import NucleotideDatasetPredictionCGFM
from ribocg2all.build_rigid_structure import kabsch_batch
import dgl

import random
import numpy as np
import math

# 固定随机种子
seed = 22
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

# 如果使用GPU
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def rigid_rotation(A, B, coords):
    """
    輸入:
    - A: Tensor [3], 旋轉前結構的方向向量 (例如片段的 P 延伸方向)
    - B: Tensor [3], 目標方向向量
    - coords: Tensor [N, 3], 旋轉前結構的所有原子座標
    
    輸出:
    - R: Tensor [3, 3], 旋轉矩陣
    - rotated_coords: Tensor [N, 3], 繞質心旋轉後並保持質心位置的座標
    """
    device = coords.device
    dtype = coords.dtype
    
    # 1. 計算原始結構的質心
    centroid = torch.mean(coords, dim=0)
    
    # 2. 將結構平移到原點 (使旋轉中心為質心)
    centered_coords = coords - centroid
    
    # 3. 計算旋轉矩陣 R (Rodrigues' formula)
    u = A / torch.norm(A)
    v = B / torch.norm(B)
    
    axis = torch.cross(u, v)
    cos_theta = torch.dot(u, v)
    sin_theta = torch.norm(axis)
    
    if sin_theta < 1e-6:
        # 如果已經平行，檢查是否反向
        if cos_theta < 0:
            # 180度旋轉處理 (隨機選一垂直軸)
            R = -torch.eye(3, device=device, dtype=dtype)
        else:
            return torch.eye(3, device=device, dtype=dtype), coords

    axis = axis / sin_theta
    ux, uy, uz = axis[0], axis[1], axis[2]
    K = torch.tensor([
        [0, -uz, uy],
        [uz, 0, -ux],
        [-uy, ux, 0]
    ], device=device, dtype=dtype)

    I = torch.eye(3, device=device, dtype=dtype)
    R = I + sin_theta * K + (1 - cos_theta) * torch.mm(K, K)
    
    # 4. 在原點應用旋轉
    rotated_centered = torch.mm(centered_coords, R.t())
    
    # 5. 將結構移回原始質心位置 (如果你想平移到新位置，改加目標 centroid)
    rotated_coords = rotated_centered + centroid
    
    return R, rotated_coords
#
def scale_vector(v, target_length):
    """
    將向量 v 調整為指定的 target_length
    """
    # 1. 計算目前的長度 (L2 Norm)
    current_length = torch.norm(v)
    
    # 2. 防止除以零（如果原始向量長度為 0）
    if current_length < 1e-8:
        return v
    
    # 3. 單位化並縮放
    v_scaled = (v / current_length) * target_length
    
    return v_scaled
#
def rebuild_martini(pred, com_pos, mask, resname_key, output_path="",device="cpu", mapping_style = None):
    weight = torch.tensor([4, 3, 3, 2, 3, 3, 3], dtype=pred.dtype, device=device)
    com_pos_tensor = torch.stack(com_pos).unsqueeze(1)
    translation = pred + com_pos_tensor.to(device)
    #
    '''
    unreasonable = translation[1:, 0, :] - translation[:-1,2,:]
    distance_ = torch.linalg.norm(unreasonable, dim=1, keepdim=True)
    mask = ((torch.abs(distance_) > 4.0)).all(dim=1)
    #
    mask_index = (torch.nonzero(mask).squeeze())
    #
    if mask_index.ndim == 0 :
        mask_index = [mask_index]
    for i in mask_index:
        p = translation[i,2,:] - translation[i,0,:]
        t = translation[i+1,0,:] - translation[i-1,2,:]
        R, new_coords = rigid_rotation(p,t,translation[i,:,:])
        v1 = translation[i-1,2,:] - new_coords[0,:]
        v2 = translation[i+1,0,:] - new_coords[2,:]
        v_com = (v1+v2)/2
        length_v_com = torch.linalg.norm(v_com)
        if length_v_com <=3.6:
            translation[i] = new_coords 
        else:
            translation[i] = new_coords + scale_vector(v_com, length_v_com - 3.6)
    '''
    #
    mask_real = (np.array(mask) * 7) + 6
    #
    cg_coords = translation.reshape(-1, 3)
    resname_key_list = [str(item[0]) for item in resname_key for _ in range(7)]
    types_list = ["BB1", "BB2", "BB3", "SC1", "SC2", "SC3", "SC4"] * translation.shape[0]
    resids_list = [item + 1 for item in range(translation.shape[0]) for _ in range(7)]
    #
    all_indices = torch.arange(cg_coords.size(0))
    mask = torch.ones(cg_coords.size(0), dtype=torch.bool)
    mask[mask_real] = False
    cg_coords_ = cg_coords[mask]
    resname_key_ = [x for i, x in enumerate(resname_key_list) if i not in mask_real]
    types_ = [x for i, x in enumerate(types_list) if i not in mask_real]
    resids_ = [x for i, x in enumerate(resids_list) if i not in mask_real]
    #
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(resname_key_)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=i+1,
                    name=types_[i],
                    resName=resname_key_[i],
                    chainID="A",
                    resSeq=resids_[i],
                    x=cg_coords_[i,0],
                    y=cg_coords_[i,1],
                    z=cg_coords_[i,2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        
        #print(f"✅ CG PDB 檔案已儲存：{output_path}")

    return cg_coords_, translation

def cg_format(cg_object):
    coord_tensor = []
    mask_list = []
    center_pos = []
    total_resid = 0
    total_resname = []

    counter = Counter(cg_object["resids"])
    keys = list(counter.keys())    
    counts = list(counter.values())
    start = 0
    for i in range(len(counts)):
        coord_sel = torch.from_numpy(cg_object["coords"][start:start + counts[i], :])
        total_resname.append(cg_object["resname"][start])
        # shift
        center = coord_sel.mean(dim=0)      # shape = (3,)
        points_translated = coord_sel
        center_pos.append(center)
        # check size == 7
        if points_translated.shape[0] != 7:
            mask_list.append(i + total_resid)
            points_translated = torch.cat([points_translated, torch.tensor([[0,0,0]])], dim=0)
        coord_tensor.append(points_translated)

        start += counts[i]
    total_resid += len(keys)

    return torch.stack(coord_tensor, dim=0), mask_list, center_pos, total_resname

def cosine_schedule(t: torch.Tensor) -> torch.Tensor:
    """
    t: tensor of shape (...), values in [0, 1]
    returns: cosine scheduled tensor in [0, 1]
    """
    return 0.5 * (1 - torch.cos(math.pi * t))
#
class cg2martini_inference:
    def __init__(self, model_path: str, mapping_style: str = "com", device:str = "cuda"):
        # model setup
        if mapping_style == "pc4pn":
            model = cg2martini_tri()
        else:
            model = cg2martini()
        model.to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        self.model = model
        self.device = device
        self.mapping_style = mapping_style
    
    def inference(self, filename: str, output: str, n_steps = 100, schedule = "linear"):
        time_steps = torch.linspace(0, 1.0, n_steps + 1).to(self.device)
        if schedule == "cosine":
            time_steps = cosine_schedule(time_steps)
        j = NucleotideDatasetPredictionCGFM(filename, cgmode = self.mapping_style)
        data = j.__getitem__(0)
        batch_graph_valid = data['graph'].to(self.device)
        #
        cg_model_valid, mask_list_valid, com_pos_valid, resname_valid = cg_format(data["cg_data"])
        x = (torch.randn_like(torch.zeros(batch_graph_valid.num_nodes(), 7, 3)) * 0.003).to(self.device)
        #(torch.zeros(batch_graph_valid.num_nodes(), 7, 3))).to(self.device)
        #x = torch.zeros(batch_graph_valid.num_nodes(), 7, 3).to(self.device)
        #
        if self.mapping_style == "pc4pn":
            geomertic_field = cg_model_valid[:,:-1,:]
            guidance_field = torch.zeros(batch_graph_valid.num_nodes(), 7, 3)
            guidance_field[:,0,:] = geomertic_field[:,0,:]
            guidance_field[:,[1,2],:] = geomertic_field[:,1,:].unsqueeze(1)
            guidance_field[:,[3,4,5,6],:] = geomertic_field[:,2,:].unsqueeze(1)
            #rotation_init, translation_init  = kabsch_batch(x[:,[0,1,3]], geomertic_field) # -> (l, 3, 3)
            #x =  (rotation_init @ x.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
            #x = guidance_field.to(self.device)
        #
        # infernce
        start_time = time.time()
        for i in range(n_steps):
            with torch.no_grad():
                if self.mapping_style == "pc4pn":
                    x = self.model.step(x, time_steps[i], time_steps[i + 1], batch_graph_valid, geomertic_field)
                else:
                    x = self.model.step(x, time_steps[i], time_steps[i + 1], batch_graph_valid)
        #            
        martini_pos = rebuild_martini(x.cpu(), com_pos_valid, mask_list_valid, resname_valid, output_path=output, mapping_style = self.mapping_style)
        end_time = time.time()
        return torch.stack(com_pos_valid).unsqueeze(1), round(end_time - start_time, 3)

    def velocity_connection(self, x, com_pos_valid, mask_list_valid, resname_valid, device="cuda", mapping_style = False):
        x_ = x.clone().detach().requires_grad_(True)
        _, pred = rebuild_martini(x_, com_pos_valid, mask_list_valid, resname_valid, output_path=f"", device = device, mapping_style = mapping_style)
        # calculate bond length
        '''
        bb1_bb2 = torch.linalg.norm(pred[:,0,:] - pred[:,1,:], dim=-1).unsqueeze(1)
        bb2_bb3 = torch.linalg.norm(pred[:,1,:] - pred[:,2,:], dim=-1).unsqueeze(1)
        bb3_bb1 = torch.linalg.norm(pred[:-1,2,:] - pred[1:,0,:], dim=-1).unsqueeze(1)
        bb3_sc1 = torch.linalg.norm(pred[:,2,:] - pred[:,3,:], dim=-1).unsqueeze(1)
        sc1_sc2 = torch.linalg.norm(pred[:,3,:] - pred[:,4,:], dim=-1).unsqueeze(1)
        sc2_sc3 = torch.linalg.norm(pred[:,4,:] - pred[:,5,:], dim=-1).unsqueeze(1)
        sc2_sc4 = torch.linalg.norm(pred[:,4,:] - pred[:,6,:], dim=-1).unsqueeze(1)
        sc3_sc4 = torch.linalg.norm(pred[:,5,:] - pred[:,6,:], dim=-1).unsqueeze(1)
        sc4_sc1 = torch.linalg.norm(pred[:,3,:] - pred[:,6,:], dim=-1).unsqueeze(1)
        '''
        bb3_bb1 = torch.linalg.norm(pred[:-1,2,:] - pred[1:,0,:], dim=-1).unsqueeze(1)
        #
        '''
        loss = (torch.sum(20000 * (bb1_bb2/10 - 0.31)**2) 
            + torch.sum(40000 * (bb2_bb3/10 - 0.202)**2) 
            + torch.sum(10000 * (bb3_bb1/10 - 0.31)**2)
            + torch.sum(28000 * (bb3_sc1/10 - 0.293)**2)
            + torch.sum(28000 * (sc1_sc2/10 - 0.234)**2)
            + torch.sum(28000 * (sc2_sc3/10 - 0.263)**2)
            + torch.sum(28000 * (sc2_sc4/10 - 0.335)**2)
            + torch.sum(28000 * (sc3_sc4/10 - 0.299)**2)
            + torch.sum(28000 * (sc4_sc1/10 - 0.162)**2)
        )
        '''
        loss = torch.sum(10000 * (bb3_bb1/10 - 0.31)**2) * 0.239
        loss.backward()
        return -x_.grad

if __name__=="__main__":
    filename = "aa2martini.pdb"
    model2aa = all2martini("../../aa2martini/weights/model_fm_rand_new_best_weights.pth", device = "cuda")
    martini_pos, inference_time = model2aa.inference(f"../../martini2aa/test_origin/3IYR_A.pdb", "./aa2martini.pdb", mapping_style = "com")
    print(inference_time)