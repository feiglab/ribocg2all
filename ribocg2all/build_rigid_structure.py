from Bio.PDB import PDBParser
from Bio.PDB.vectors import calc_dihedral, calc_angle
from tqdm import trange
import torch.nn.functional as F
from psfgen import PsfGen
import numpy as np
import traceback
import warnings
import time
import torch
import os
warnings.filterwarnings("ignore")

from .calculate_properties import get_first_three_indices_flat_list

ATOM_NAMES = ["O3'", "P", "O1P", "O2P", "O5'"]
 
_PERMS3 = torch.tensor([
    [0, 1, 2], [0, 2, 1], [1, 0, 2],
    [1, 2, 0], [2, 0, 1], [2, 1, 0],
], dtype=torch.long)
 
 
def assign_phosphate_chirality(
    coords: torch.Tensor,
    o3p_dist_tol: float = 0.05,
) -> torch.Tensor:
    """
    批次判斷磷酸基團幾何，將 O3'、O1P、O2P 分配到正確座標。
 
    O1P/O2P 定義：以 (O3'-P)×(O5'-P) 法向量為基準，
                  投影為正者 = O1P，投影為負者 = O2P。
 
    Parameters
    ----------
    coords : torch.Tensor, shape (B, L, 5, 3)
        輸入順序 [O3'(?), P, O1P(?), O2P(?), O5']
    o3p_dist_tol : float
        O3' 辨識的距離差閾值（Å），預設 0.05。
 
    Returns
    -------
    torch.Tensor, shape (B, L, 5, 3)
        重排後座標，順序 [O3', P, O1P, O2P, O5']
    """
    assert coords.ndim == 4 and coords.shape[-2:] == (5, 3), \
        f"需要 (B, L, 5, 3)，收到 {tuple(coords.shape)}"
 
    coords = coords.float()
    B, L   = coords.shape[:2]
    device = coords.device
 
    p   = coords[:, :, 1, :]             # (B, L, 3) 固定
    o5p = coords[:, :, 4, :]             # (B, L, 3) 固定
 
    # 三個候選 (B, L, 3, 3)
    cands = coords[:, :, [0, 2, 3], :]
 
    # ── 步驟 1：O3' = 到 O5' 距離最遠者 ──────────────────────────────────────
    dist_o5p           = (cands - o5p.unsqueeze(2)).norm(dim=-1)   # (B, L, 3)
    srt_dist, srt_idx  = dist_o5p.sort(dim=-1, descending=True)
    o3p_slot           = srt_idx[:, :, 0]                          # (B, L)
    gap                = srt_dist[:, :, 0] - srt_dist[:, :, 1]
    use_dist           = gap > o3p_dist_tol                         # (B, L) bool
 
    o3p_coord = cands.gather(
        2, o3p_slot[:, :, None, None].expand(B, L, 1, 3)
    ).squeeze(2)                                                    # (B, L, 3)
 
    # ── 步驟 2：O1P/O2P 用法向量投影定義 ─────────────────────────────────────
    # 法向量 n = (O3' - P) × (O5' - P)，shape (B, L, 3)
    n = torch.linalg.cross(o3p_coord - p, o5p - p, dim=-1)        # (B, L, 3)
 
    # 取出剩餘兩個非橋接氧
    arange3  = torch.arange(3, device=device).view(1, 1, 3).expand(B, L, 3)
    sort_key = arange3.float() + (arange3 == o3p_slot.unsqueeze(-1)).float() * 100
    two_idx  = sort_key.argsort(dim=-1)[:, :, :2]                  # (B, L, 2)
 
    two_cands = cands.gather(
        2, two_idx[:, :, :, None].expand(B, L, 2, 3)
    )                                                               # (B, L, 2, 3)
 
    # 計算兩個候選相對於 P 的向量，投影到 n
    # proj[..., k] = dot(cand_k - P, n)
    proj = ((two_cands - p.unsqueeze(2)) * n.unsqueeze(2)).sum(dim=-1)  # (B, L, 2)
 
    # O1P = proj < 0（法向量負側），O2P = proj > 0（正側）
    # argmin(proj) 給 O1P 的 index
    o1p_local = proj.argmin(dim=-1)                                 # (B, L), 值 ∈ {0,1}
    o2p_local = 1 - o1p_local
 
    o1p = two_cands.gather(
        2, o1p_local[:, :, None, None].expand(B, L, 1, 3)
    ).squeeze(2)                                                    # (B, L, 3)
    o2p = two_cands.gather(
        2, o2p_local[:, :, None, None].expand(B, L, 1, 3)
    ).squeeze(2)
 
    # ── 步驟 3：退回全排列（O3' 距離不明確時）──────────────────────────────
    if not use_dist.all():
        perms3  = _PERMS3.to(device)
        all3    = cands[:, :, perms3, :]                            # (B, L, 6, 3, 3)
 
        # 對每種排列計算 n 和投影，選 O3' 讓其餘兩個投影符號最明確的排列
        o3p3  = all3[:, :, :, 0, :]                                 # (B, L, 6, 3)
        rem3  = all3[:, :, :, 1:, :]                                # (B, L, 6, 2, 3)
 
        p6    = p.unsqueeze(2).expand_as(o3p3)
        o5p6  = o5p.unsqueeze(2).expand_as(o3p3)
        n6    = torch.linalg.cross(o3p3 - p6, o5p6 - p6, dim=-1)  # (B, L, 6, 3)
 
        # 投影兩個剩餘氧到 n6
        proj6 = ((rem3 - p.unsqueeze(2).unsqueeze(3)) *
                  n6.unsqueeze(3)).sum(dim=-1)                      # (B, L, 6, 2)
 
        # 選 O3' 排列：兩個剩餘氧的投影絕對值最大（最明確分開）
        clarity = proj6.abs().min(dim=-1).values                    # (B, L, 6)
        best3   = clarity.argmax(dim=-1)                            # (B, L)
 
        best3_a = all3.gather(
            2, best3[:, :, None, None, None].expand(B, L, 1, 3, 3)
        ).squeeze(2)                                                # (B, L, 3, 3)
        best_n  = n6.gather(
            2, best3[:, :, None, None].expand(B, L, 1, 3)
        ).squeeze(2)                                                # (B, L, 3)
 
        o3p3_best = best3_a[:, :, 0, :]
        rem3_best = best3_a[:, :, 1:, :]                           # (B, L, 2, 3)
        proj3_best = ((rem3_best - p.unsqueeze(2)) *
                       best_n.unsqueeze(2)).sum(dim=-1)             # (B, L, 2)
        o1p3_local = proj3_best.argmin(dim=-1)
        o2p3_local = 1 - o1p3_local
        o1p3 = rem3_best.gather(
            2, o1p3_local[:, :, None, None].expand(B, L, 1, 3)
        ).squeeze(2)
        o2p3 = rem3_best.gather(
            2, o2p3_local[:, :, None, None].expand(B, L, 1, 3)
        ).squeeze(2)
 
        m         = (~use_dist)[:, :, None]
        o3p_coord = torch.where(m.expand_as(o3p_coord), o3p3_best, o3p_coord)
        o1p       = torch.where(m.expand_as(o1p),       o1p3,      o1p)
        o2p       = torch.where(m.expand_as(o2p),       o2p3,      o2p)
 
    return torch.stack([o3p_coord, p, o1p, o2p, o5p], dim=2)

def gram_schmidt_torch(M):
    """
    使用 Gram-Schmidt 過程將一個 3x3 矩陣正交化。
    
    Args:
        M (torch.Tensor): 一個 3x3 的矩陣 Tensor。

    Returns:
        torch.Tensor: 一個正交化的 3x3 旋轉矩陣。
    """
    # 確保輸入是 3x3 矩陣
    if M.shape != (3, 3):
        raise ValueError("輸入矩陣必須是 3x3")
        
    # 將矩陣的列向量取出
    v1 = M[0, :]
    v2 = M[1, :]
    v3 = M[2, :]

    # --- 步驟 1: 正交化第一列 ---
    # 將第一個向量正規化
    u1 = v1 / torch.linalg.norm(v1)

    # --- 步驟 2: 正交化第二列 ---
    # 從 v2 減去其在 u1 上的投影
    u2 = v2 - torch.dot(v2, u1) * u1
    # 正規化 u2
    u2 = u2 / torch.linalg.norm(u2)

    # --- 步驟 3: 正交化第三列 ---
    # 從 v3 減去其在 u1 和 u2 上的投影
    u3 = v3 - torch.dot(v3, u1) * u1 - torch.dot(v3, u2) * u2
    # 正規化 u3
    u3 = u3 / torch.linalg.norm(u3)

    # 將正交化後的向量組合回矩陣
    R = torch.stack([u1, u2, u3], dim=1)

    # 檢查並修正行列式，確保是純旋轉（det=1）而非旋轉+反射（det=-1）
    if torch.linalg.det(R) < 0:
        R[:, 2] = -R[:, 2]
        
    return R

def gram_schmidt_batch_torch(M):
    """
    對批次 (l, 3, 3) 矩陣使用 Gram-Schmidt 過程正交化。

    Args:
        M (torch.Tensor): (l, 3, 3) 的矩陣張量。

    Returns:
        torch.Tensor: (l, 3, 3) 的正交化旋轉矩陣。
    """
    if M.ndim != 3 or M.shape[1:] != (3, 3):
        raise ValueError("輸入必須是 (l, 3, 3)")

    # 取每個矩陣的行向量
    v1 = M[:, 0, :]  # (l, 3)
    v2 = M[:, 1, :]
    v3 = M[:, 2, :]

    # --- u1 ---
    u1 = v1 / torch.linalg.norm(v1, dim=1, keepdim=True)

    # --- u2 ---
    proj_v2_u1 = (v2 * u1).sum(dim=1, keepdim=True) * u1
    u2 = v2 - proj_v2_u1
    u2 = u2 / torch.linalg.norm(u2, dim=1, keepdim=True)

    # --- u3 ---
    proj_v3_u1 = (v3 * u1).sum(dim=1, keepdim=True) * u1
    proj_v3_u2 = (v3 * u2).sum(dim=1, keepdim=True) * u2
    u3 = v3 - proj_v3_u1 - proj_v3_u2
    u3 = u3 / torch.linalg.norm(u3, dim=1, keepdim=True)

    # 拼回 (l, 3, 3)，這裡 u1, u2, u3 分別是 (l, 3)
    R = torch.stack([u1, u2, u3], dim=1)

    # 確保 det=1（純旋轉）
    det = torch.linalg.det(R)  # (l,)
    mask = det < 0
    R[mask, :, 2] = -R[mask, :, 2]

    return R

def compute_O4_prime_position_torch(C5_prime, C4_prime, C3_prime,
                                   bond_length, bond_angle_deg, improper_angle_deg):
    """
    根據已知三個原子的三維座標，以及鍵長、鍵角、improper angle，推算 O4' 的座標。
    此版本使用 torch.Tensor 進行計算。

    參數：
        C5_prime: list/torch.Tensor, (3,) C5' 座標
        C4_prime: list/torch.Tensor, (3,) C4' 座標
        C3_prime: list/torch.Tensor, (3,) C3' 座標
        bond_length: float, C4'-O4' 的鍵長（Å）
        bond_angle_deg: float, O4'-C4'-C3' 的鍵角（degree）
        improper_angle_deg: float, improper angle / dihedral 定義為 O4'-C4'-C3'-C5'（degree）

    回傳：
        O4_prime: torch.Tensor, (3,) O4' 座標
    """
    # 將輸入轉換為 torch.Tensor
    C5_prime = C5_prime if isinstance(C5_prime, torch.Tensor) else torch.tensor(C5_prime, dtype=torch.float32)
    C4_prime = C4_prime if isinstance(C4_prime, torch.Tensor) else torch.tensor(C4_prime, dtype=torch.float32)
    C3_prime = C3_prime if isinstance(C3_prime, torch.Tensor) else torch.tensor(C3_prime, dtype=torch.float32)

    # 將角度轉為弧度
    # 將 float 轉換為 torch.Tensor 再進行 deg2rad
    #theta = torch.deg2rad(torch.tensor(bond_angle_deg, dtype=torch.float32))
    #phi = torch.deg2rad(torch.tensor(improper_angle_deg, dtype=torch.float32))
    theta = torch.deg2rad(bond_angle_deg)
    phi = torch.deg2rad(improper_angle_deg)

    # 建立局部坐標系：z 軸朝向 C3'-C4'
    z_axis = C3_prime - C4_prime
    # 使用 torch.linalg.norm 計算範數
    z_axis_norm = torch.linalg.norm(z_axis)
    z_axis = z_axis / z_axis_norm if z_axis_norm > 1e-6 else torch.zeros_like(z_axis) # 避免除以零

    # y 軸初步為 C5'-C4' 投影到與 z 垂直的平面
    v = C5_prime - C4_prime
    # 使用 torch.dot 計算點積
    y_axis = v - torch.dot(v, z_axis) * z_axis
    y_axis_norm = torch.linalg.norm(y_axis)
    y_axis = y_axis / y_axis_norm if y_axis_norm > 1e-6 else torch.zeros_like(y_axis) # 避免除以零

    # x 軸為 y × z
    # 使用 torch.cross 計算叉積
    x_axis = torch.cross(y_axis, z_axis)
    # 確保 x_axis 也是單位向量
    x_axis_norm = torch.linalg.norm(x_axis)
    x_axis = x_axis / x_axis_norm if x_axis_norm > 1e-6 else torch.zeros_like(x_axis) # 避免除以零


    # O4' 的 local 座標（以 C4' 為原點）
    # 使用 torch 的三角函數
    '''
    local_O4 = torch.tensor([
        bond_length * torch.sin(theta) * torch.cos(phi),
        bond_length * torch.sin(theta) * torch.sin(phi),
        bond_length * torch.cos(theta)
    ], dtype=torch.float32)
    '''
    local_O4 = torch.cat([
        (bond_length * torch.sin(theta) * torch.cos(phi)).unsqueeze(0),
        (bond_length * torch.sin(theta) * torch.sin(phi)).unsqueeze(0),
        (bond_length * torch.cos(theta)).unsqueeze(0)
    ])

    # 組合旋轉矩陣並轉換回 global 坐標
    # 使用 torch.stack 和 permute 來構建正確的旋轉矩陣 (3x3)
    # np.column_stack 在 PyTorch 中可以用 torch.stack(..., dim=1) 或 torch.cat(..., dim=1) 實現
    rotation = torch.stack((x_axis, y_axis, z_axis), dim=1) # 應該是 (3,3) 矩陣，每一列是一個基向量
    
    # 使用 torch.matmul 或 @ 進行矩陣乘法
    global_O4 = C4_prime + torch.matmul(rotation, local_O4)

    return global_O4

def compute_O4_prime_position_torch_batch(C5_prime, C4_prime, C3_prime,
                                               bond_length, bond_angle_deg, improper_angle_deg):
    """
    根據已知三個原子的三維座標，以及鍵長、鍵角、improper angle，推算 O4' 的座標。
    此版本使用 torch.Tensor 進行計算，並支援 (L, 1, 3) 的批次輸入。

    參數：
        C5_prime: torch.Tensor, (L, 1, 3) 或 (L, 3) 或 (3,) C5' 座標
        C4_prime: torch.Tensor, (L, 1, 3) 或 (L, 3) 或 (3,) C4' 座標
        C3_prime: torch.Tensor, (L, 1, 3) 或 (L, 3) 或 (3,) C3' 座標
        bond_length: float/torch.Tensor, C4'-O4' 的鍵長（Å），可以是 (L,) 或單一 float
        bond_angle_deg: float/torch.Tensor, O4'-C4'-C3' 的鍵角（degree），可以是 (L,) 或單一 float
        improper_angle_deg: float/torch.Tensor, improper angle / dihedral（degree），可以是 (L,) 或單一 float

    回傳：
        O4_prime: torch.Tensor, (L, 3) O4' 座標
    """
    # 統一將所有輸入轉換為 (N, 3) 的形狀
    def _reshape_input(x):
        x = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
        if x.dim() == 3:  # 處理 (L, 1, 3) 的情況
            return x.squeeze(1)
        if x.dim() == 1:  # 處理 (3,) 的情況
            return x.unsqueeze(0)
        return x

    C5_prime = _reshape_input(C5_prime)
    C4_prime = _reshape_input(C4_prime)
    C3_prime = _reshape_input(C3_prime)

    # 確保 bond_length, bond_angle_deg, improper_angle_deg 也是 tensor
    bond_length = torch.as_tensor(bond_length, dtype=torch.float32)
    bond_angle_deg = torch.as_tensor(bond_angle_deg, dtype=torch.float32)
    improper_angle_deg = torch.as_tensor(improper_angle_deg, dtype=torch.float32)

    # 如果 bond_params 是單一值，將其擴展為與座標批次大小相同
    num_batches = C3_prime.shape[0]
    if bond_length.dim() == 0:
        bond_length = bond_length.expand(num_batches)
    if bond_angle_deg.dim() == 0:
        bond_angle_deg = bond_angle_deg.expand(num_batches)
    if improper_angle_deg.dim() == 0:
        improper_angle_deg = improper_angle_deg.expand(num_batches)

    # 將角度轉為弧度
    theta = torch.deg2rad(bond_angle_deg)
    phi = torch.deg2rad(improper_angle_deg)

    # 計算 z 軸向量 (批次)
    z_axis = C3_prime - C4_prime
    z_axis_norm = torch.linalg.norm(z_axis, dim=-1, keepdim=True)
    z_axis = torch.where(z_axis_norm > 1e-6, z_axis / z_axis_norm, torch.zeros_like(z_axis))

    # 計算 y 軸向量 (批次)
    v = C5_prime - C4_prime
    v_dot_z = torch.sum(v * z_axis, dim=1, keepdim=True)
    y_axis = v - v_dot_z * z_axis
    y_axis_norm = torch.linalg.norm(y_axis, dim=-1, keepdim=True)
    y_axis = torch.where(y_axis_norm > 1e-6, y_axis / y_axis_norm, torch.zeros_like(y_axis))

    # 計算 x 軸向量 (批次)
    x_axis = torch.cross(y_axis, z_axis, dim=1)
    x_axis_norm = torch.linalg.norm(x_axis, dim=-1, keepdim=True)
    x_axis = torch.where(x_axis_norm > 1e-6, x_axis / x_axis_norm, torch.zeros_like(x_axis))

    # O4' 的 local 座標 (批次)
    local_O4 = torch.stack([
        bond_length * torch.sin(theta) * torch.cos(phi),
        bond_length * torch.sin(theta) * torch.sin(phi),
        bond_length * torch.cos(theta)
    ], dim=1)

    # 組合旋轉矩陣 (批次)
    rotation = torch.stack((x_axis, y_axis, z_axis), dim=2)

    # 進行批次矩陣乘法
    global_O4 = C4_prime + torch.bmm(rotation, local_O4.unsqueeze(-1)).squeeze(-1)

    return global_O4

def calculate_next_atom_coords_torch(coords_A, coords_B, coords_C, bond_length, bond_angle, torsion_angle):
    """
    根據前三個原子 A, B, C 的座標，以及鍵長、鍵角和扭轉角，計算第四個原子 D 的座標。
    此版本使用 torch.Tensor 進行計算。

    參數:
    coords_A (list/torch.Tensor): 原子 A 的座標 [x, y, z]。
    coords_B (list/torch.Tensor): 原子 B 的座標 [x, y, z]。
    coords_C (list/torch.Tensor): 原子 C 的座標 [x, y, z]。
    bond_length (float): C-D 之間的鍵長。
    bond_angle (float): B-C-D 的鍵角 (單位：度)。
    torsion_angle (float): A-B-C-D 的扭轉角 (單位：度)。

    返回:
    torch.Tensor: 原子 D 的座標 [x, y, z]。
    """
    # 將輸入轉換為 torch.Tensor 以便於向量運算
    # 如果輸入已經是 Tensor，則直接使用；否則，從 list 轉換
    A = coords_A if isinstance(coords_A, torch.Tensor) else torch.tensor(coords_A, dtype=torch.float32)
    B = coords_B if isinstance(coords_B, torch.Tensor) else torch.tensor(coords_B, dtype=torch.float32)
    C = coords_C if isinstance(coords_C, torch.Tensor) else torch.tensor(coords_C, dtype=torch.float32)

    # 將角度從度轉換為弧度，因為 torch 的三角函數使用弧度
    #bond_angle_rad = torch.deg2rad(torch.tensor(bond_angle, dtype=torch.float32))
    #torsion_angle_rad = torch.deg2rad(torch.tensor(torsion_angle, dtype=torch.float32))
    bond_angle_rad = torch.deg2rad(bond_angle)
    torsion_angle_rad = torch.deg2rad(torsion_angle)

    # 1. 定義從 B 到 C 和從 B 到 A 的向量
    v_BC = C - B
    v_BA = A - B

    # 2. 建立局部座標系的基向量
    # u_BC 是沿著 B-C 鍵的單位向量
    # 使用 torch.linalg.norm 來計算向量的範數 (長度)
    
    u_BC = v_BC / (torch.linalg.norm(v_BC) + 1e-6)

    # u_normal 是垂直於 A-B-C 平面的單位向量 (透過叉積計算)
    # 使用 torch.cross 來計算向量的叉積
    n_plane = torch.cross(v_BA, v_BC)
    u_normal = n_plane / (torch.linalg.norm(n_plane) + 1e-6)

    # u_perp 是同時垂直於 u_BC 和 u_normal 的單位向量，它位於 A-B-C 平面內
    u_perp = torch.cross(u_normal, u_BC)

    # 3. 計算 D 相對於 C 的位置向量 v_CD
    # 該向量由三個基向量的線性組合而成
    # - 沿著 u_BC 方向的分量 (受鍵角影響)
    # - 沿著 u_perp 方向的分量 (受鍵角和扭轉角影響)
    # - 沿著 u_normal 方向的分量 (受鍵角和扭轉角影響)
    v_CD = bond_length * (
        -torch.cos(bond_angle_rad) * u_BC +
        torch.sin(bond_angle_rad) * torch.cos(torsion_angle_rad) * u_perp +
        torch.sin(bond_angle_rad) * torch.sin(torsion_angle_rad) * u_normal
    )
    
    # 4. 計算原子 D 的最終座標
    coords_D = C + v_CD
    
    return coords_D

def calculate_next_atom_coords_batch_torch(coords_A, coords_B, coords_C, bond_length, bond_angle_rad, torsion_angle_rad):
    """
    根據前三個原子 A, B, C 的座標批次，以及鍵長、鍵角和扭轉角，計算第四個原子 D 的座標批次。
    此版本使用 torch.Tensor 進行批次計算。

    參數:
    coords_A (torch.Tensor): 原子 A 的座標批次，形狀為 (l, 3)。
    coords_B (torch.Tensor): 原子 B 的座標批次，形狀為 (l, 3)。
    coords_C (torch.Tensor): 原子 C 的座標批次，形狀為 (l, 3)。
    bond_length (torch.Tensor): C-D 之間的鍵長，形狀為 (l, 1)。
    bond_angle (torch.Tensor): B-C-D 的鍵角 (單位：度)，形狀為 (l, 1)。
    torsion_angle (torch.Tensor): A-B-C-D 的扭轉角 (單位：度)，形狀為 (l, 1)。

    返回:
    torch.Tensor: 原子 D 的座標批次，形狀為 (l, 3)。
    """
    # 確保輸入的張量形狀正確
    if not (coords_A.ndim == 2 and coords_A.shape[1] == 3 and
            coords_B.ndim == 2 and coords_B.shape[1] == 3 and
            coords_C.ndim == 2 and coords_C.shape[1] == 3):
        coords_A = coords_A.unsqueeze(0)
        coords_B = coords_B.unsqueeze(0)
        coords_C = coords_C.unsqueeze(0)


    if not (bond_length.ndim == 2 and bond_length.shape[1] == 1 and
            bond_angle_rad.ndim == 2 and bond_angle_rad.shape[1] == 1 and
            torsion_angle_rad.ndim == 2 and torsion_angle_rad.shape[1] == 1):
        raise ValueError("bond_length, bond_angle, torsion_angle 必須是形狀為 (l, 1) 的張量。")

    # 將角度從度轉換為弧度
    #bond_angle_rad = torch.deg2rad(bond_angle)
    #torsion_angle_rad = torch.deg2rad(torsion_angle)

    # 1. 定義從 B 到 C 和從 B 到 A 的向量
    # 向量化運算，v_BC 和 v_BA 的形狀均為 (l, 3)
    v_BC = coords_C - coords_B
    v_BA = coords_A - coords_B

    # 2. 建立局部座標系的基向量
    # 計算 L2 範數時，指定 dim=1 確保對每個 (l, 3) 向量進行計算
    # keepdim=True 保持維度為 (l, 1)，以便後續廣播運算
    norm_v_BC = torch.linalg.norm(v_BC, dim=1, keepdim=True)
    u_BC = v_BC / (norm_v_BC + 1e-6)

    # 使用 torch.cross 進行批次叉積，形狀為 (l, 3)
    n_plane = torch.cross(v_BA, v_BC, dim=1)
    norm_n_plane = torch.linalg.norm(n_plane, dim=1, keepdim=True)
    u_normal = n_plane / (norm_n_plane + 1e-6)

    # u_perp 同樣是批次叉積，形狀為 (l, 3)
    u_perp = torch.cross(u_normal, u_BC, dim=1)

    # 3. 計算 D 相對於 C 的位置向量 v_CD
    # 所有運算都是元素對應相乘和相加，廣播會自動處理
    # 鍵長、角度的張量形狀為 (l, 1)，可以與形狀為 (l, 3) 的向量進行廣播運算
    v_CD = bond_length * (
        -torch.cos(bond_angle_rad) * u_BC +
        torch.sin(bond_angle_rad) * torch.cos(torsion_angle_rad) * u_perp +
        torch.sin(bond_angle_rad) * torch.sin(torsion_angle_rad) * u_normal
    )
    
    # 4. 計算原子 D 的最終座標
    coords_D = coords_C + v_CD
    
    return coords_D.unsqueeze(1)

def third_point_batch_torch(P1, P2, bond_length, bond_angle):
    """
    P1: (l,3)
    P2: (l,3)
    bond_length: (l,1)
    bond_angle: (l,1) [radians]
    return: (l,3) -> P3
    """
    # 向量 v12 = P1 - P2
    v12 = P1 - P2
    # 單位向量 e1 = v12 / |v12|
    e1 = v12 / torch.norm(v12, dim=1, keepdim=True)

    # 建立一個不平行的臨時向量 tmp
    tmp = torch.tensor([0.0, 0.0, 1.0], device=P1.device).expand_as(P1)
    
    # 檢查並修正與 e1 平行的情況
    dot_product = torch.abs((e1 * tmp).sum(dim=1))
    parallel_mask = torch.isclose(dot_product, torch.tensor(1.0, device=P1.device), atol=1e-5)
    
    # 如果 e1 平行於 tmp ([0,0,1])，則改用另一個不平行的向量 [0,1,0]
    tmp[parallel_mask] = torch.tensor([0.0, 1.0, 0.0], device=P1.device)
    
    # e2 是一個與 e1 正交的向量
    # e2 = e1 x tmp
    e2 = torch.cross(e1, tmp, dim=1)
    e2 = e2 / torch.norm(e2, dim=1, keepdim=True)
    
    # 重新計算 P3 的位置
    displacement_vector = bond_length * (
        torch.cos(bond_angle) * e1 + 
        torch.sin(bond_angle) * (-e2)
    )

    P3 = P2 + displacement_vector

    return P3

def calculate_na_info(pdb_file_path):
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    sc_atom_list = {
        "U": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
        "DT": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C5M", "C6"],
        "DC": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
        "DG": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
        "DA": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
        "C": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
        "G": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
        "A": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"]
    }

    parser = PDBParser()
    structure = parser.get_structure("RNA", pdb_file_path)
    torsion_angles = []
    for model in structure:
        for chain in model:
            residues = list(chain.get_residues())
            # skip protein
            if all(name.get_resname() in allowed_names for name in residues) != True:
                continue

            residue_count = 0
            residues_list = [i.get_id()[1] for i in residues]
            for i in range(len(residues)):
                res_id = residues[i].get_id()
                resname = residues[i].get_resname()
                segid = residues[i].segid.strip()

                if resname == "GUA":
                    resname = "G"
                elif resname == "ADE":
                    resname = "A"
                elif resname == "CYT":
                    resname = "C"
                elif resname == "URA":
                    resname = "U"
                elif resname == "THY":
                    resname = "DT"

                # skip ligand
                if resname not in ("A", "C", "U", "G", "DA", "DC", "DT", "DG"):
                    continue
                
                # skip first and last
                if residue_count == 0 or residue_count == len(residues)-1:
                    residue_count += 1
                    continue
                #
                angles = {
                    'resname': resname,
                    'alpha': None,
                    'beta': None,
                    'gamma': None,
                    'delta': None,
                    'epsilon': None,
                    'zeta': None,
                    'puck': None,
                    'alpha_a': None,
                    'beta_a': None,
                    'gamma_a': None,
                    'delta_a': None,
                    'epsilon_a': None,
                    'zeta_a': None,
                    'alpha_b': None,
                    'beta_b': None,
                    'gamma_b': None,
                    'delta_b': None,
                    'epsilon_b': None,
                    'zeta_b': None,
                    'unit_pos': None,
                    'unit_pos_origin': None,
                    'v0': None,
                    'v1': None,
                    'v2': None,
                    'v3': None,
                    'v4': None
                }

                # get info
                try:
                    try:
                        o3_prime_prev = residues[i-1]['O3\''].get_vector()
                        p = residues[i]['P'].get_vector()
                        o5_prime = residues[i]['O5\''].get_vector()
                        c5_prime = residues[i]['C5\''].get_vector()
                        c4_prime = residues[i]['C4\''].get_vector()
                        c3_prime = residues[i]['C3\''].get_vector()
                        o4_prime = residues[i]['O4\''].get_vector()
                        c1_prime = residues[i]['C1\''].get_vector()
                        c2_prime = residues[i]['C2\''].get_vector()
                        o3_prime = residues[i]['O3\''].get_vector()
                        p_next = residues[i+1]['P'].get_vector()
                        o5_prime_next = residues[i+1]['O5\''].get_vector()

                        try:
                            o1p = residues[i]['O1P'].get_vector()
                            o2p = residues[i]['O2P'].get_vector()
                        except:
                            o1p = residues[i]['OP1'].get_vector()
                            o2p = residues[i]['OP2'].get_vector()
  

                        # position
                        bb_sc_coordinates = [
                            o3_prime_prev.get_array(),
                            p.get_array(),
                            o1p.get_array(),
                            o2p.get_array(),
                            o5_prime.get_array(),
                            c5_prime.get_array(),
                            c4_prime.get_array(),
                            o4_prime.get_array(),
                            c3_prime.get_array(),
                            o3_prime.get_array(),
                            c2_prime.get_array(),
                            c1_prime.get_array(),
                        ]
                        #
                        for sc_id in sc_atom_list[resname]:
                            try: 
                                bb_sc_coordinates.append(residues[i][sc_id].get_vector().get_array())
                            except: # except CT C5M/C7
                                bb_sc_coordinates.append(residues[i]["C7"].get_vector().get_array())

                        for pad in range(23 - len(bb_sc_coordinates)):
                            bb_sc_coordinates.append(np.array([0.0,0.0,0.0]))

                        all_coordinates_ = torch.tensor(bb_sc_coordinates, dtype=torch.float32)
                        #assign_phosphate_chirality(all_coordinates_[])

                        angles['unit_pos_origin'] = all_coordinates_
         
                        # alpha
                        angles['alpha'] = torch.tensor(calc_dihedral(o3_prime_prev, p, o5_prime, c5_prime))
                        angles['alpha_a'] = torch.tensor(calc_angle(p, o5_prime, c5_prime))
                        angles['alpha_b'] = torch.tensor((o5_prime - c5_prime).norm())

                        # beta
                        angles['beta'] = torch.tensor(calc_dihedral(p, o5_prime, c5_prime, c4_prime))
                        angles['beta_a'] = torch.tensor(calc_angle(o5_prime, c5_prime, c4_prime))
                        angles['beta_b'] = torch.tensor((c5_prime -  c4_prime).norm())

                        # gemma
                        angles['gamma'] = torch.tensor(calc_dihedral(o5_prime, c5_prime, c4_prime, c3_prime))
                        angles['gamma_a'] = torch.tensor(calc_angle(c5_prime, c4_prime, c3_prime))
                        angles['gamma_b'] = torch.tensor((c4_prime - c3_prime).norm())

                        # delta
                        angles['delta'] = torch.tensor(calc_dihedral(c5_prime, c4_prime, c3_prime, o3_prime))
                        angles['delta_a'] = torch.tensor(calc_angle(c4_prime, c3_prime, o3_prime))
                        angles['delta_b'] = torch.tensor((c3_prime - o3_prime).norm())

                        # epsilon
                        angles['epsilon'] = torch.tensor(calc_dihedral(c4_prime, c3_prime, o3_prime, p_next))
                        angles['epsilon_a'] = torch.tensor(calc_angle(c3_prime, o3_prime, p_next))
                        angles['epsilon_b'] = torch.tensor((o3_prime - p_next).norm())

                        # zeta
                        angles['zeta'] = torch.tensor(calc_dihedral(c3_prime, o3_prime, p_next, o5_prime_next))
                        angles['zeta_a'] = torch.tensor(calc_angle(o3_prime, p_next, o5_prime_next))
                        angles['zeta_b'] = torch.tensor((p_next - o5_prime_next).norm())                        

                        # sugar pucker
                        angles['v0'] = torch.tensor(calc_dihedral(c4_prime, o4_prime,c1_prime,c2_prime))
                        angles['v1'] = torch.tensor(calc_dihedral(o4_prime, c1_prime,c2_prime,c3_prime))
                        angles['v2'] = torch.tensor(calc_dihedral(c1_prime, c2_prime,c3_prime,c4_prime))
                        angles['v3'] = torch.tensor(calc_dihedral(c2_prime, c3_prime,c4_prime,o4_prime))
                        angles['v4'] = torch.tensor(calc_dihedral(c3_prime, c4_prime,o4_prime,c1_prime))
                    
                    except:
                        print(traceback.format_exc())

                except KeyError:
                    pass

                #torsion_angles[segid+str(res_id[1])] = angles
                torsion_angles.append(angles)
                residue_count += 1

    return torsion_angles

def kabsch(P: torch.Tensor, Q: torch.Tensor):
    """
    使用 Kabsch algorithm 對齊兩組點 P (Nx3), Q (Nx3)，皆為 torch.Tensor
    回傳旋轉矩陣 R (3x3), 平移向量 t (3,)
    """
    assert P.shape == Q.shape
    assert P.shape[1] == 3

    centroid_P = P.mean(dim=0)
    centroid_Q = Q.mean(dim=0)

    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    H = P_centered.T @ Q_centered
    U, S, Vt = torch.linalg.svd(H, full_matrices=False)

    R = Vt.T @ U.T

    # 處理反射：保證右手座標系（det(R) == 1）
    if torch.det(R) < 0:
        # 建立 Vt 的副本，然後在副本上進行修改，避免原地操作
        Vt_modified = Vt.clone()
        Vt_modified[-1, :] *= -1
        R = Vt_modified.T @ U.T

    t = centroid_Q - R @ centroid_P

    return R, t

def kabsch_batch(P: torch.Tensor, Q: torch.Tensor):
    """
    使用 Kabsch algorithm 對齊兩組點 P (B, N, 3), Q (B, N, 3)
    回傳批次旋轉矩陣 R (B, 3, 3), 批次平移向量 t (B, 3)
    """
    assert P.shape == Q.shape
    assert P.shape[-1] == 3
    
    B, N, _ = P.shape

    # 1. 計算質心
    # 維度 dim=1，沿著 N 個點的維度取平均，結果為 (B, 1, 3)
    centroid_P = P.mean(dim=1, keepdim=True)
    centroid_Q = Q.mean(dim=1, keepdim=True)

    # 2. 質心居中
    # 這裡利用廣播機制，自動將 (B, 1, 3) 減去 (B, N, 3)
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # 3. 計算協方差矩陣 H
    # P_centered.transpose(-2, -1) 將形狀由 (B, N, 3) 轉置為 (B, 3, N)
    # 矩陣乘法後，H 的形狀為 (B, 3, 3)
    H = P_centered.transpose(-2, -1) @ Q_centered

    # 4. 進行奇異值分解 (SVD)
    # torch.linalg.svd 支援批次輸入，會對每個批次獨立進行 SVD
    # U, S, Vt 的形狀分別為 (B, 3, 3), (B, 3), (B, 3, 3)
    U, S, Vt = torch.linalg.svd(H, full_matrices=False)

    # 5. 計算旋轉矩陣 R
    # R 的形狀為 (B, 3, 3)
    R = Vt.transpose(-2, -1) @ U.transpose(-2, -1)

    # 6. 處理反射：保證右手座標系 (det(R) == 1)
    # 檢查每個批次的行列式
    det_R = torch.linalg.det(R)
    
    # 使用克隆來避免原地修改
    # 這裡使用 torch.where 處理批次中的每個旋轉矩陣
    # 如果 det_R < 0，則修改 Vt_modified 的最後一列
    # 如果 det_R >= 0，則 Vt_modified 保持不變
    Vt_modified = Vt.clone()
    Vt_modified[det_R < 0, -1, :] *= -1
    
    R = Vt_modified.transpose(-2, -1) @ U.transpose(-2, -1)

    # 7. 計算平移向量 t
    # t 的形狀為 (B, 3)
    t = centroid_Q.squeeze(1) - (R @ centroid_P.squeeze(1).unsqueeze(-1)).squeeze(-1)
    
    # 依據你的需求，t 可以是 (744, 3) 或 (744, 1, 3)
    # 如果需要 (744, 1, 3)，可以這樣回傳
    # t_expanded = t.unsqueeze(1)
    # return R, t_expanded
    
    return R, t

def rotate_point(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, theta: torch.Tensor):
    """
    可微分的旋轉
    """
    A = A.to(torch.float32)
    B = B.to(torch.float32)
    C = C.to(torch.float32)
    #D = D.to(torch.float32)

    # 軸方向單位向量
    u = B - A
    u = u / torch.norm(u)

    ux, uy, uz = u
    cos_t = torch.cos(torch.deg2rad(theta))
    sin_t = torch.sin(torch.deg2rad(theta))

    R = torch.stack([
    torch.stack([cos_t + ux*ux*(1-cos_t),     ux*uy*(1-cos_t) - uz*sin_t, ux*uz*(1-cos_t) + uy*sin_t]),
    torch.stack([uy*ux*(1-cos_t) + uz*sin_t, cos_t + uy*uy*(1-cos_t),     uy*uz*(1-cos_t) - ux*sin_t]),
    torch.stack([uz*ux*(1-cos_t) - uy*sin_t, uz*uy*(1-cos_t) + ux*sin_t, cos_t + uz*uz*(1-cos_t)])], dim=0)
    # 將 C 以 A 為原點旋轉

    C_shifted = C - A
    C_rot = torch.matmul(C_shifted, R) + A

    #D_shifted = D - A
    #D_rot = torch.matmul(D_shifted, R) + A

    return C_rot, R

def rotate_points_batch(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: torch.Tensor, theta_list: torch.Tensor):
    """
    可微分的旋轉 (支援 A,B,C,D shape 為 (1,3))
    A, B, C, D: shape (1, 3)
    theta_list: shape (N,) 單位為弧度
    return:
        C_rot_all: shape (N, 3)
        R_all: shape (N, 3, 3)
    """

    A = A.squeeze(0).to(torch.float32)
    B = B.squeeze(0).to(torch.float32)
    C0 = C.squeeze(0).to(torch.float32)
    D = D.squeeze(0).to(torch.float32)

    #D = D.squeeze(0).to(torch.float32)
    theta_list = theta_list.to(torch.float32)

    u = B - A
    u = u / torch.norm(u)
    ux, uy, uz = u

    cos_t = torch.cos(torch.deg2rad(theta_list))
    sin_t = torch.sin(torch.deg2rad(theta_list))

    R_all = torch.stack([
        torch.stack([cos_t + ux*ux*(1-cos_t),
                     ux*uy*(1-cos_t) - uz*sin_t,
                     ux*uz*(1-cos_t) + uy*sin_t], dim=-1),
        torch.stack([uy*ux*(1-cos_t) + uz*sin_t,
                     cos_t + uy*uy*(1-cos_t),
                     uy*uz*(1-cos_t) - ux*sin_t], dim=-1),
        torch.stack([uz*ux*(1-cos_t) - uy*sin_t,
                     uz*uy*(1-cos_t) + ux*sin_t,
                     cos_t + uz*uz*(1-cos_t)], dim=-1)
    ], dim=-2)  # (N, 3, 3)

    N = theta_list.shape[0]

    C0_shifted = (C0 - A).unsqueeze(0).repeat(N, 1).unsqueeze(-1)  # (N, 3, 1)
    D_shifted = (D - A).unsqueeze(0).repeat(N, 1).unsqueeze(-1)  # (N, 3, 1)

    C0_rot_all = torch.bmm(R_all, C0_shifted).squeeze(-1) + A
    D_rot_all = torch.bmm(R_all, D_shifted).squeeze(-1) + A

    return C0_rot_all, D_rot_all, R_all

def align_fragment(coords_batch, cg_model, output="", device = "cpu", mode = "opt", align = True):
    bb_index = get_first_three_indices_flat_list(cg_model['resids']) # need remove
    resname_key = [cg_model['resname'][i] for i in bb_index[::3]]
    bb_coord = [torch.from_numpy(cg_model['coords'][i]) for i in bb_index]
    bb_coord_sidechain = [torch.from_numpy(cg_model['coords'][i+3]) for i in bb_index]
    if align == True:
        # calculate COM
        coord_key = []
        for ck_ in range(int(len(bb_coord)/3)):
            if ck_ == 0:
                bb1 = bb_coord[ck_*3] * 4
                total_num = 10
            else:
                bb1 = bb_coord[ck_*3] * 5
                total_num = 11
            bb2 = bb_coord[ck_*3 + 1] * 3
            bb3 = bb_coord[ck_*3 + 2] * 3
            coord_key.append((bb1 + bb2 + bb3) / total_num)
        #
        # translation and rotation
        first_coord = coords_batch[:, 0, :]
        second_coord = coords_batch[:, [2, 3, 4], :].mean(dim=1, keepdim=True)
        third_coord = coords_batch[:, [5, 6, 7], :].mean(dim=1, keepdim=True)
        pesudo_tensor = torch.cat((first_coord.unsqueeze(1), second_coord, third_coord), dim=1)
        rotation_init, translation_init  = kabsch_batch(pesudo_tensor, (torch.stack(bb_coord).reshape(-1, 3, 3)).to(device)) # -> (l, 3, 3)
        #
        coord_alignment =  (rotation_init @ coords_batch.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
        #
        # add sidechain (with template)
        sidechain_dict = {
            "A":torch.tensor([[6.089, -12.681,  10.735],
                            [7.439, -12.448,  10.596],
                            [9.517, -11.856,  11.016],
                            [8.284, -11.950,  11.514],
                            [9.090, -12.683,   8.899],
                            [9.537, -13.013,   7.683],
                            [9.965, -12.181,   9.795],
                            [5.671, -13.180,   9.528],
                            [6.626, -13.287,   8.643],
                            [7.753, -12.828,   9.304],
                            [10e10,10e10,10e10]]),
            "C":torch.tensor([[-0.879, -25.563,   9.130],
                            [-0.797, -25.733,   7.779],
                            [1.433, -25.037,   9.225],
                            [0.256, -25.202,   9.867],
                            [0.156, -25.042,  11.093],
                            [0.364, -25.601,   7.137],
                            [1.504, -25.231,   7.907],
                            [2.687, -25.068,   7.314],
                            [10e10,10e10,10e10],
                            [10e10,10e10,10e10],
                            [10e10,10e10,10e10]]),
            "G":torch.tensor([[0.653, -29.073, 7.128],
                                [1.370, -28.792, 8.267],
                                [1.893, -28.690, 10.414],
                                [0.994, -29.082,  9.530],
                                [1.678, -28.906, 11.715],
                                [3.475, -27.749,  8.795],
                                [4.556, -27.177,  8.612],
                                [3.067, -28.059, 10.088],
                                [1.406, -28.609,  6.075],
                                [2.529, -28.059,  6.448],
                                [2.520, -28.168,  7.832]]),
            "U":torch.tensor([[8.510,  -9.500,   8.309],
                            [7.224,  -9.974,   8.450],
                            [8.535, -10.378,   6.154],
                            [9.216,  -9.698,   7.131],
                            [10.358,  -9.304,   6.964],
                            [6.595, -10.635,   7.473],
                            [7.255, -10.872,   6.228],
                            [6.774, -11.447,   5.251],
                            [10e10,10e10,10e10],
                            [10e10,10e10,10e10],
                            [10e10,10e10,10e10]])
        }
        #
        sidechain_align_dict = {
            "A": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                            torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
            "C": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
            "G": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
            "U": torch.stack([torch.mean(sidechain_dict["U"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["U"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["U"][[5,6,7],:],dim = 0),])
        }
        #
        sidechain_align_tensor = torch.stack([sidechain_align_dict[x] for x in resname_key])
        sidechain_tensor = torch.stack([sidechain_dict[x] for x in resname_key])
        cg_align_tensor = torch.stack(bb_coord_sidechain).reshape(-1,3,3)
        #
        rotation_init, translation_init  = kabsch_batch(sidechain_align_tensor, cg_align_tensor) # -> (l, 3, 3)
        sidechain_coord_alignment =  (rotation_init @ sidechain_tensor.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
        #
        if mode == "opt":
            # for structure refinement
            # check connection (O3' - P) and (C1' - N)
            unreasonable = coord_alignment[:-1, 8, :] - coord_alignment[1:, 0, :]
            unreasonable2 = coord_alignment[:-1, 7, :] - sidechain_coord_alignment[:-1,0,:]
            distance_ = torch.linalg.norm(unreasonable, dim=1, keepdim=True)
            distance_2 = torch.linalg.norm(unreasonable2, dim=1, keepdim=True)
            mask = ((torch.abs(distance_) < 1.4) | (torch.abs(distance_) > 1.8)).all(dim=1)
            mask2 = ((torch.abs(distance_2) < 1.4) | (torch.abs(distance_2) > 1.8)).all(dim=1)
            #
            mask_index1 = (torch.nonzero(mask).squeeze())
            mask_index2 = (torch.nonzero(mask2).squeeze())
            
            #
            
            if mask_index1.ndim == 0 and mask_index2.ndim == 0:
                mask_index = [mask_index1]
            elif mask_index1.ndim != 0 and mask_index2.ndim == 0:
                mask_index = mask_index1
            elif mask_index1.ndim == 0 and mask_index2.ndim != 0:
                mask_index = mask_index2
            else:
                mask_index = torch.unique(torch.cat((mask_index1, mask_index2)))
            
            #mask_index = mask_index1
            #if mask_index.ndim == 0 :
            #    mask_index = [mask_index]
            #
            theta_list = torch.linspace(-180, 180, 360)
            for unit_i in mask_index:
      
                # (C1' - N)
                new_o3, new_c1, R_  = rotate_points_batch(coord_alignment[unit_i, 0,:], coord_alignment[unit_i, 6,:], coord_alignment[unit_i, 8,:], coord_alignment[unit_i, 7,:], theta_list)
                loss = torch.linalg.norm(new_c1 - sidechain_coord_alignment[unit_i, 0, :].unsqueeze(0), dim=1)
                try:
                    idx = torch.where((loss >= 1.4) & (loss <= 1.8))[0][0]
                    coord_alignment[unit_i, :, :] = torch.matmul(R_[idx], (coord_alignment[unit_i, :,:] - coord_alignment[unit_i, 0,:]).T).T + coord_alignment[unit_i, 0,:]
                except:
                    #idx = torch.argmin(loss1)
                    print(traceback.format_exc())
                    pass
      

                # delta (P - O3')
                new_o3,new_c1, R_  = rotate_points_batch(coord_alignment[unit_i, 0,:], coord_alignment[unit_i, 6,:], coord_alignment[unit_i, 8,:], coord_alignment[unit_i, 7,:], theta_list)
                loss1 = torch.linalg.norm(new_o3 - coord_alignment[unit_i + 1, 0, :].unsqueeze(0), dim=1)
                try:
                    idx = torch.where((loss1 >= 1.4) & (loss1 <= 1.8))[0][-1]
                    coord_alignment[unit_i, :, :] = torch.matmul(R_[idx], (coord_alignment[unit_i, :,:] - coord_alignment[unit_i, 0,:]).T).T + coord_alignment[unit_i, 0,:]
                    coord_alignment[unit_i, 8, :] = new_o3[idx]
                except:
                    idx = torch.argmin(loss1)
                    coord_alignment[unit_i, 8, :] = new_o3[idx]
                    print(traceback.format_exc())
                    pass
      
            new_o3, new_c1, R_  = rotate_points_batch(coord_alignment[-1, 0,:], coord_alignment[-1, 6,:], coord_alignment[-1, 8,:], coord_alignment[-1, 7,:], theta_list)
            loss2 = torch.linalg.norm(new_c1 - sidechain_coord_alignment[-1, 0, :].unsqueeze(0), dim=1)
            try:
                idx = torch.where((loss2 >= 1.4) & (loss2 <= 1.8))[0][0]
                coord_alignment[-1, :, :] = torch.matmul(R_[idx], (coord_alignment[-1, :,:] - coord_alignment[-1, 0,:]).T).T + coord_alignment[-1, 0,:]
                #coord_alignment[-1, 8, :] = new_o3[idx]
            except:
                idx = torch.argmin(loss1)
                coord_alignment[-1, :, :] = torch.matmul(R_[idx], (coord_alignment[-1, :,:] - coord_alignment[-1, 0,:]).T).T + coord_alignment[-1, 0,:]
                #coord_alignment[-1, 8, :] = new_o3[idx]
                print(traceback.format_exc())
                pass
      
    else:
        bb_index = get_first_three_indices_flat_list(cg_model['resids']) # need remove
        resname_key = [cg_model['resname'][i] for i in bb_index[::3]]
        coord_alignment = coords_batch
    #
    
    coord_alignment_ = torch.cat([coord_alignment, sidechain_coord_alignment], dim = 1)
    #
    new_coords = coord_alignment_.reshape(-1, 3)
    mask = (abs(new_coords) < 10e4).any(dim=1)
    new_coords = new_coords[mask]
    #
    # writefile
    if output!="":
        # build info list
        total_key_index = {
            "A": {
                "resids": np.array([1] *19),
                "resname": ["A"] * 19,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "C": {
                "resids": np.array([1] *17),
                "resname": ["C"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "G": {
                "resids": np.array([1] *20),
                "resname": ["G"] * 20,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "U": {
                "resids": np.array([1] *17),
                "resname": ["U"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'O4']
            }
        }
        resname_key_list = []
        types_list = []
        resids_list = []
        for i in range(len(resname_key)):
            resname_key_list += total_key_index[resname_key[i]]["resname"]
            types_list += total_key_index[resname_key[i]]["atom_list"]
            resids_list += list(total_key_index[resname_key[i]]["resids"]*(i+1))
        #
        print(f"output file with: {output}")
        file_name = output.split(".")[0]
        with open(file_name+".pdb", "w") as f:
            for i in range(len(new_coords)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=i+1,
                    name=types_list[i],
                    resName=resname_key_list[i],
                    chainID="A",
                    resSeq=resids_list[i],
                    x=new_coords[i][0],
                    y=new_coords[i][1],
                    z=new_coords[i][2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        #
        gen = PsfGen()  # Suppress output since there's too much
        gen.read_topology("top_all36_na.rtf")

        # Set up an alias for histidine protonation states
        gen.alias_residue(top_resname="ADE", pdb_resname="A")
        gen.alias_residue(top_resname="GUA", pdb_resname="G")
        gen.alias_residue(top_resname="CYT", pdb_resname="C")
        gen.alias_residue(top_resname="URA", pdb_resname="U")

        # Read protein
        gen.add_segment(segid="RNA", pdbfile=file_name+".pdb", first = "5TER", last = "3TER")
        gen.read_coords(segid="RNA", filename=file_name+".pdb")

        # Regenerate
        gen.regenerate_angles()
        gen.regenerate_dihedrals()
        gen.guess_coords()

        # Write
        gen.write_psf(filename=file_name+".psf")
        gen.write_pdb(filename=file_name+".pdb")
    #
    return new_coords

def align_fragment_fix(coords_batch, cg_model, output="", device = "cpu", mode = "opt", align = True):
    bb_index = get_first_three_indices_flat_list(cg_model['resids']) # need remove
    resname_key = [cg_model['resname'][i] for i in bb_index[::3]]
    bb_coord = [torch.from_numpy(cg_model['coords'][i]) for i in bb_index]
    bb_coord_sidechain = [torch.from_numpy(cg_model['coords'][i+3]) for i in bb_index]
    # modification 
    bb_coord_tensor = torch.stack(bb_coord).reshape(-1, 3, 3)
    move_vector = calculate_movement_vector(bb_coord_tensor[:-1,2,:], bb_coord_tensor[1:,0,:])
    bb_coord_tensor[1:,0,:] += move_vector
    #
    if align == True:
        #
        # translation and rotation
        first_coord = coords_batch[:, 0, :]
        second_coord = coords_batch[:, [2, 3, 4], :].mean(dim=1, keepdim=True)
        third_coord = coords_batch[:, [5, 6, 7], :].mean(dim=1, keepdim=True)
        pesudo_tensor = torch.cat((first_coord.unsqueeze(1), second_coord, third_coord), dim=1)
        rotation_init, translation_init  = kabsch_batch(pesudo_tensor, (bb_coord_tensor).to(device)) # -> (l, 3, 3)
        #
        coord_alignment =  (rotation_init @ coords_batch.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
        #
        # add sidechain (with template)
        sidechain_dict = {
            "A":torch.tensor([[6.089, -12.681,  10.735],
                            [7.439, -12.448,  10.596],
                            [9.517, -11.856,  11.016],
                            [8.284, -11.950,  11.514],
                            [9.090, -12.683,   8.899],
                            [9.537, -13.013,   7.683],
                            [9.965, -12.181,   9.795],
                            [5.671, -13.180,   9.528],
                            [6.626, -13.287,   8.643],
                            [7.753, -12.828,   9.304],
                            [10e100,10e100,10e100]]),
            "DA":torch.tensor([[6.089, -12.681,  10.735],
                            [7.439, -12.448,  10.596],
                            [9.517, -11.856,  11.016],
                            [8.284, -11.950,  11.514],
                            [9.090, -12.683,   8.899],
                            [9.537, -13.013,   7.683],
                            [9.965, -12.181,   9.795],
                            [5.671, -13.180,   9.528],
                            [6.626, -13.287,   8.643],
                            [7.753, -12.828,   9.304],
                            [10e100,10e100,10e100]]),
            "C":torch.tensor([[-0.879, -25.563,   9.130],
                            [-0.797, -25.733,   7.779],
                            [1.433, -25.037,   9.225],
                            [0.256, -25.202,   9.867],
                            [0.156, -25.042,  11.093],
                            [0.364, -25.601,   7.137],
                            [1.504, -25.231,   7.907],
                            [2.687, -25.068,   7.314],
                            [10e100,10e100,10e100],
                            [10e100,10e100,10e100],
                            [10e100,10e100,10e100]]),
            "DC":torch.tensor([[-0.879, -25.563,   9.130],
                            [-0.797, -25.733,   7.779],
                            [1.433, -25.037,   9.225],
                            [0.256, -25.202,   9.867],
                            [0.156, -25.042,  11.093],
                            [0.364, -25.601,   7.137],
                            [1.504, -25.231,   7.907],
                            [2.687, -25.068,   7.314],
                            [10e100,10e100,10e100],
                            [10e100,10e100,10e100],
                            [10e100,10e100,10e100]]),
            "G":torch.tensor([[0.653, -29.073, 7.128],
                              [1.370, -28.792, 8.267],
                              [1.893, -28.690, 10.414],
                              [0.994, -29.082,  9.530],
                              [1.678, -28.906, 11.715],
                              [3.475, -27.749,  8.795],
                              [4.556, -27.177,  8.612],
                              [3.067, -28.059, 10.088],
                              [1.406, -28.609,  6.075],
                              [2.529, -28.059,  6.448],
                              [2.520, -28.168,  7.832]]),
            "DG":torch.tensor([[0.653, -29.073, 7.128],
                              [1.370, -28.792, 8.267],
                              [1.893, -28.690, 10.414],
                              [0.994, -29.082,  9.530],
                              [1.678, -28.906, 11.715],
                              [3.475, -27.749,  8.795],
                              [4.556, -27.177,  8.612],
                              [3.067, -28.059, 10.088],
                              [1.406, -28.609,  6.075],
                              [2.529, -28.059,  6.448],
                              [2.520, -28.168,  7.832]]),
            "U":torch.tensor([[8.510,  -9.500,   8.309],
                            [7.224,  -9.974,   8.450],
                            [8.535, -10.378,   6.154],
                            [9.216,  -9.698,   7.131],
                            [10.358,  -9.304,   6.964],
                            [6.595, -10.635,   7.473],
                            [7.255, -10.872,   6.228],
                            [6.774, -11.447,   5.251],
                            [10e100,10e100,10e100],
                            [10e100,10e100,10e100],
                            [10e100,10e100,10e100]]),
            "DT":torch.tensor([[68.671,  91.561, -71.660],
                              [69.402,  90.893, -70.723],
                              [67.330,  91.851, -71.468],
                              [66.665,  92.481, -72.292],
                              [66.779,  91.423, -70.279],
                              [67.453,  90.745, -69.283],
                              [66.858,  90.425, -68.259],
                              [68.851,  90.489, -69.572],
                              [69.648,  89.758, -68.532],
                              [10e100,10e100,10e100],
                              [10e100,10e100,10e100]])
        }
        #
        sidechain_align_dict = {
            "A": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                            torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
            "DA": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                            torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
            "C": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
            "DC": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
            "G": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
            "DG": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
            "U": torch.stack([torch.mean(sidechain_dict["U"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["U"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["U"][[5,6,7],:],dim = 0),]),
            "DT": torch.stack([torch.mean(sidechain_dict["DT"][[0,1],:],dim = 0),
                            torch.mean(sidechain_dict["DT"][[2,3,4],:],dim = 0),
                            torch.mean(sidechain_dict["DT"][[5,6,7,8],:],dim = 0),])
        }
        #
        sidechain_align_tensor = torch.stack([sidechain_align_dict[x] for x in resname_key])
        sidechain_tensor = torch.stack([sidechain_dict[x] for x in resname_key])
        cg_align_tensor = torch.stack(bb_coord_sidechain).reshape(-1,3,3)
        #
        rotation_init, translation_init  = kabsch_batch(sidechain_align_tensor, cg_align_tensor) # -> (l, 3, 3)
        sidechain_coord_alignment =  (rotation_init @ sidechain_tensor.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
        #
        if mode == "opt":
            # for structure refinement
            # check connection (O3' - P) and (C1' - N)
            unreasonable = coord_alignment[:-1, 8, :] - coord_alignment[1:, 0, :]
            unreasonable2 = coord_alignment[:-1, 7, :] - sidechain_coord_alignment[:-1,0,:]
            distance_ = torch.linalg.norm(unreasonable, dim=1, keepdim=True)
            distance_2 = torch.linalg.norm(unreasonable2, dim=1, keepdim=True)
            mask = ((torch.abs(distance_) < 1.4) | (torch.abs(distance_) > 1.8)).all(dim=1)
            mask2 = ((torch.abs(distance_2) < 1.4) | (torch.abs(distance_2) > 1.8)).all(dim=1)
            #
            mask_index1 = (torch.nonzero(mask).squeeze())
            mask_index2 = (torch.nonzero(mask2).squeeze())
            #
            if mask_index1.ndim == 0 and mask_index2.ndim == 0:
                mask_index = [mask_index1]
            elif mask_index1.ndim != 0 and mask_index2.ndim == 0:
                mask_index = mask_index1
            elif mask_index1.ndim == 0 and mask_index2.ndim != 0:
                mask_index = mask_index2
            else:
                mask_index = torch.unique(torch.cat((mask_index1, mask_index2)))
            
            #mask_index = mask_index1
            #if mask_index.ndim == 0 :
            #    mask_index = [mask_index]
            #
            theta_list = torch.linspace(-180, 180, 360)
            for unit_i in mask_index:
      
                # (C1' - N)
                new_o3, new_c1, R_  = rotate_points_batch(coord_alignment[unit_i, 0,:], coord_alignment[unit_i, 6,:], coord_alignment[unit_i, 8,:], coord_alignment[unit_i, 7,:], theta_list)
                loss = torch.linalg.norm(new_c1 - sidechain_coord_alignment[unit_i, 0, :].unsqueeze(0), dim=1)
                try:
                    idx = torch.where((loss >= 1.4) & (loss <= 1.8))[0][0]
                    coord_alignment[unit_i, :, :] = torch.matmul(R_[idx], (coord_alignment[unit_i, :,:] - coord_alignment[unit_i, 0,:]).T).T + coord_alignment[unit_i, 0,:]
                except:
                    #idx = torch.argmin(loss1)
                    #print(traceback.format_exc())
                    pass
      

                # delta (P - O3')
                new_o3,new_c1, R_  = rotate_points_batch(coord_alignment[unit_i, 0,:], coord_alignment[unit_i, 6,:], coord_alignment[unit_i, 8,:], coord_alignment[unit_i, 7,:], theta_list)
                loss1 = torch.linalg.norm(new_o3 - coord_alignment[unit_i + 1, 0, :].unsqueeze(0), dim=1)
                try:
                    idx = torch.where((loss1 >= 1.4) & (loss1 <= 1.8))[0][-1]
                    coord_alignment[unit_i, :, :] = torch.matmul(R_[idx], (coord_alignment[unit_i, :,:] - coord_alignment[unit_i, 0,:]).T).T + coord_alignment[unit_i, 0,:]
                    coord_alignment[unit_i, 8, :] = new_o3[idx]
                except:
                    idx = torch.argmin(loss1)
                    coord_alignment[unit_i, 8, :] = new_o3[idx]
                    #print(traceback.format_exc())
                    pass
      
            new_o3, new_c1, R_  = rotate_points_batch(coord_alignment[-1, 0,:], coord_alignment[-1, 6,:], coord_alignment[-1, 8,:], coord_alignment[-1, 7,:], theta_list)
            loss2 = torch.linalg.norm(new_c1 - sidechain_coord_alignment[-1, 0, :].unsqueeze(0), dim=1)
            try:
                idx = torch.where((loss2 >= 1.4) & (loss2 <= 1.8))[0][0]
                coord_alignment[-1, :, :] = torch.matmul(R_[idx], (coord_alignment[-1, :,:] - coord_alignment[-1, 0,:]).T).T + coord_alignment[-1, 0,:]
                #coord_alignment[-1, 8, :] = new_o3[idx]
            except:
                idx = torch.argmin(loss1)
                coord_alignment[-1, :, :] = torch.matmul(R_[idx], (coord_alignment[-1, :,:] - coord_alignment[-1, 0,:]).T).T + coord_alignment[-1, 0,:]
                #coord_alignment[-1, 8, :] = new_o3[idx]
                #print(traceback.format_exc())
                pass

            #
            # optimize O3'-P
            new_o3 = move_points_batch(coord_alignment[1:,0,:], coord_alignment[:-1,5,:], coord_alignment[:-1,8,:])
            coord_alignment[:-1,8,:] = new_o3
            #print(torch.linalg.norm(coord_alignment[:-1,5,:] - coord_alignment[:-1,8,:], dim=1,keepdim=True))
            #print(torch.linalg.norm(coord_alignment[1:,0,:] - coord_alignment[:-1,8,:], dim=1,keepdim=True))
    else:
        bb_index = get_first_three_indices_flat_list(cg_model['resids']) # need remove
        resname_key = [cg_model['resname'][i] for i in bb_index[::3]]
        coord_alignment = coords_batch
    #
    coord_alignment_ = torch.cat([coord_alignment, sidechain_coord_alignment], dim = 1)
    #
    new_coords = coord_alignment_.reshape(-1, 3)
    mask = (abs(new_coords) < 1e8).any(dim=1)
    new_coords = new_coords[mask]
    #
    # writefile
    if output!="":
        # build info list
        total_key_index = {
            "A": {
                "resids": np.array([1] *19),
                "resname": ["A"] * 19,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "DA": {
                "resids": np.array([1] *19),
                "resname": ["DA"] * 19,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "C": {
                "resids": np.array([1] *17),
                "resname": ["C"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "DC": {
                "resids": np.array([1] *17),
                "resname": ["DC"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "G": {
                "resids": np.array([1] *20),
                "resname": ["G"] * 20,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "DG": {
                "resids": np.array([1] *20),
                "resname": ["DG"] * 20,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "U": {
                "resids": np.array([1] *17),
                "resname": ["U"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'O4']
            },
            "DT": {
                "resids": np.array([1] *18),
                "resname": ["DT"] * 18,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'C2', 'O2', 'N3', 'C4', 'O4', 'C5', 'C5M']
            }

        }
        resname_key_list = []
        types_list = []
        resids_list = []
        for i in range(len(resname_key)):
            resname_key_list += total_key_index[resname_key[i]]["resname"]
            types_list += total_key_index[resname_key[i]]["atom_list"]
            resids_list += list(total_key_index[resname_key[i]]["resids"]*(i+1))

        #
        print(f"output file with: {output}")
        #file_name = (output.split("/")[-1]).split(".")[0]
        file_name = output.split(".pdb")[0]
        with open(file_name+".pdb", "w") as f:
                for i in range(len(new_coords)):
                    line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                        serial=i+1,
                        name=types_list[i],
                        resName=resname_key_list[i],
                        chainID="A",
                        resSeq=resids_list[i],
                        x=new_coords[i][0],
                        y=new_coords[i][1],
                        z=new_coords[i][2],
                        occupancy=1.00,
                        bFactor=0.00,
                        element="A"
                    )
                    f.write(line + "\n")
        #

        gen = PsfGen(output="/dev/null")  # Suppress output since there's too much
        gen.read_topology("top_all36_na.rtf")

        # Set up name
        gen.alias_residue(top_resname="ADE", pdb_resname="A")
        gen.alias_residue(top_resname="GUA", pdb_resname="G")
        gen.alias_residue(top_resname="CYT", pdb_resname="C")
        gen.alias_residue(top_resname="URA", pdb_resname="U")
        gen.alias_residue(top_resname="ADE", pdb_resname="DA")
        gen.alias_residue(top_resname="GUA", pdb_resname="DG")
        gen.alias_residue(top_resname="CYT", pdb_resname="DC")
        gen.alias_residue(top_resname="THY", pdb_resname="DT")

        # Read protein
        if "DT" in resname_key_list:
            gen.add_segment(segid="A", pdbfile=file_name+".pdb")
            uniq_resid = list(set(resids_list))
            for i in uniq_resid:
                target = [("A",str(i))]
                gen.patch(patchname='DEO5', targets = target) 
        else:
            gen.add_segment(segid="A", pdbfile=file_name+".pdb")
            #gen.add_segment(segid="A", pdbfile=file_name+".pdb", first = "5TER", last = "3TER")
        gen.read_coords(segid="A", filename=file_name+".pdb")

        # Regenerate
        gen.regenerate_angles()
        gen.regenerate_dihedrals()
        gen.guess_coords()

        # Write
        gen.write_psf(filename=file_name+".psf")
        gen.write_pdb(filename=file_name+".pdb")
        time.sleep(0.5)
    #
    return new_coords

def move_points_batch(A, B, C, target_dist=1.61, ratio=0.54):
    """
    A, B, C: (L, 3)
    修正：確保 AC' 的長度精確等於 target_dist
    """
    # 1. 計算向量 AB 與其長度
    v = B - A
    v_norm = torch.norm(v, dim=1, keepdim=True)
    u = v / (v_norm + 1e-8) # 單位向量
    
    # 2. 根據比例計算基準點 M
    M = (1.0 - ratio) * A + ratio * B
    
    # 3. 計算垂直方向 w_dir
    # 我們需要知道 C 相對於 AB 直線的方向
    AC = C - A
    proj_dist = torch.sum(AC * u, dim=1, keepdim=True)
    P = A + proj_dist * u
    w_vec = C - P 
    w_norm = torch.norm(w_vec, dim=1, keepdim=True)
    w_dir = w_vec / (w_norm + 1e-8)
    
    # 4. 【關鍵修正】計算從 A 到 M 的實際距離
    # 如果 M 在 0.58 處，dist_AM = v_norm * 0.58
    dist_AM = v_norm * ratio
    
    # 5. 根據畢氏定理計算目標高度 h
    # h^2 + dist_AM^2 = target_dist^2
    h_sq = (target_dist ** 2) - (dist_AM ** 2)
    
    # 6. 判斷與合成
    mask = h_sq > 0
    
    # 如果條件允許，計算能讓 AC' = target_dist 的高度
    w_target = torch.sqrt(torch.clamp(h_sq, min=0.0)) * w_dir
    
    # 如果 h_sq <= 0 (代表 A 到 M 的距離已經超過 target_dist)，則保留原垂直位移
    final_w = torch.where(mask, w_target, w_vec)
    
    C_prime = M + final_w
    
    return C_prime

def calculate_movement_vector(A: torch.Tensor, B: torch.Tensor, distance_increase: float = 0.5) -> torch.Tensor:
    """
    計算將點 B 沿著向量 AB 的方向平移特定距離 (distance_increase)
    所需的移動向量。點 A 為固定點。

    Args:
        A (torch.Tensor): 固定點的座標，形狀為 (b, 3)。
        B (torch.Tensor): 移動點的座標，形狀為 (b, 3)。
        distance_increase (float): 額外增加的距離，預設為 0.5。

    Returns:
        torch.Tensor: 移動向量，形狀為 (b, 3)。
    """
    # 1. 計算向量 AB: (b, 3)
    # 這是從 A 指向 B 的向量
    vector_AB = B - A

    # 2. 計算向量 AB 的長度 (L): (b, 1)
    # torch.norm(dim=1, keepdim=True) 會沿著維度 1 (x, y, z) 計算 L2 範數 (長度)
    # keepdim=True 確保輸出形狀為 (b, 1)，方便後續廣播運算。
    length_AB = torch.norm(vector_AB, dim=1, keepdim=True)

    # 處理特殊情況：如果 A 和 B 相同，長度為 0。
    # 設置一個極小的數 epsilon 來避免除以零。
    epsilon = 1e-6
    # 確保長度 L 至少是 epsilon
    safe_length_AB = torch.clamp(length_AB, min=epsilon)

    # 3. 計算方向單位向量 (u_hat): (b, 3)
    # 使用廣播 (broadcasting) 將 (b, 3) 的 vector_AB 除以 (b, 1) 的 safe_length_AB
    unit_vector = vector_AB / safe_length_AB

    # 4. 計算移動向量 (V_move): (b, 3)
    # 移動向量 = 額外距離 * 單位向量
    movement_vector = distance_increase * unit_vector
    
    # 考慮長度為 0 的情況：如果 A == B (length_AB < epsilon)，移動向量應為 0。
    # 這裡我們利用 torch.where 來判斷
    # condition = length_AB < epsilon  # (b, 1)
    
    # torch.where 可以在特定條件下替換 tensor 的值
    # where(condition, value_if_true, value_if_false)
    # 如果長度接近 0，則返回一個全 0 向量，否則返回計算出的 movement_vector。
    is_zero_length = (length_AB < epsilon).float() # (b, 1) 轉換成 float (1.0 或 0.0)
    
    # 當 is_zero_length 為 1.0 時，movement_vector 會被 (1.0 * 0) 覆蓋，結果為 0
    # 當 is_zero_length 為 0.0 時，movement_vector 會被 (0.0 * 0 + 1.0 * movement_vector) 覆蓋，結果不變
    movement_vector = (1.0 - is_zero_length) * movement_vector
    
    # 💡 簡潔處理零向量（由於 safe_length_AB 的設計，這個步驟通常是可選的，但能確保魯棒性）
    # 因為當 length_AB 接近 0 時，unit_vector 雖然是有限值（0 / epsilon），但 movement_vector 仍然很小。
    # 這裡只返回標準的計算結果，因為 epsilon 處理已經足夠：
    return movement_vector

def compute_bond_angle_degrees(A, B, C):
    """
    計算 A-B-C 三點之間的夾角 (Degrees)。
    Input: A, B, C 各為 (B, 3) 的 Tensor
    Output: (B, 1) 的 Tensor，範圍在 [0, 180]
    """
    # 1. 建立從頂點 B 出發的兩個向量
    u = A - B
    v = C - B

    # 2. 計算點積 (Dot product)
    # dim=-1 表示在最後一個維度 (XYZ) 做運算
    dot_product = torch.sum(u * v, dim=-1)

    # 3. 計算向量長度 (L2 Norm)
    # 加上 eps=1e-8 防止除以零（當點重合時）
    u_norm = torch.norm(u, dim=-1)
    v_norm = torch.norm(v, dim=-1)

    # 4. 計算 Cosine 值
    cosine_theta = dot_product / (u_norm * v_norm + 1e-8)

    # 5. 數值截斷 (避免浮點數誤差導致超過 1 或 小於 -1，這會讓 acos 噴 NaN)
    cosine_theta = torch.clamp(cosine_theta, -1.0, 1.0)

    # 6. 轉為角度
    radians = torch.acos(cosine_theta)
    degrees = torch.rad2deg(radians)

    return degrees

def calculate_torsion_angle(A, B, C, D):
    """
    計算四點 A, B, C, D 形成的 Torsion Angle (Dihedral Angle)
    Input: A, B, C, D 均為 (B, 3) 的 torch.Tensor
    Output: angle 為 (B, 1) 的 torch.Tensor，單位為弧度 (radians)
    """
    # 1. 建立向量
    b1 = A - B
    b2 = C - B
    b3 = D - C

    # 2. 計算法向量 (Normal vectors)
    # n1 為平面 ABC 的法向量, n2 為平面 BCD 的法向量
    n1 = torch.cross(b1, b2, dim=-1)
    n2 = torch.cross(b2, b3, dim=-1)

    # 3. 正規化法向量 (增加數值穩定性)
    n1 = torch.nn.functional.normalize(n1, dim=-1)
    n2 = torch.nn.functional.normalize(n2, dim=-1)
    
    # 4. 建立正交基準以計算帶正負號的角度
    # 我們需要一個與 n1 垂直且在平面內的向量 m1
    b2_norm = torch.nn.functional.normalize(b2, dim=-1)
    m1 = torch.cross(n1, b2_norm, dim=-1)

    # 5. 使用 atan2(y, x) 計算角度
    # x 是兩個法向量的點積 (cos)
    # y 是 n1 與 n2 叉積後在 b2 方向上的投影 (sin)
    x = torch.sum(n1 * n2, dim=-1)
    y = torch.sum(m1 * n2, dim=-1)

    angle = torch.rad2deg(torch.atan2(y, x))
    
    return angle.unsqueeze(-1)

def rotate_point_axis(A, B, C, theta_deg = 180):
    """
    將點 C 繞著由 A 指向 B 的軸旋轉 theta_deg 度。
    
    Input:
        A, B, C: 點座標，形狀為 (B, 3)
        theta_deg: 旋轉角度（角度制），可以是純量或形狀為 (B, 1) 的 Tensor
    Output:
        C_new: 旋轉後的座標 (B, 3)
    """
    # 角度轉弧度
    theta = theta_deg * (torch.pi / 180.0)
    if not isinstance(theta, torch.Tensor):
        theta = torch.tensor(theta)
    
    # 1. 定義單位旋轉軸 k
    axis = B - A
    k = torch.nn.functional.normalize(axis, dim=-1) # (B, 3)

    # 2. 將 C 平移到以 A 為原點的座標系
    v = C - A # (B, 3)

    # 3. 準備公式所需的各個項
    # 計算外積 (k x v)
    k_cross_v = torch.cross(k, v, dim=-1) # (B, 3)
    
    # 計算內積 (k ‧ v)
    k_dot_v = torch.sum(k * v, dim=-1, keepdim=True) # (B, 1)

    # 4. 羅德里格旋轉公式
    # v_new = v*cosθ + (k x v)*sinθ + k*(k ‧ v)*(1 - cosθ)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    
    v_new = (v * cos_t + 
             k_cross_v * sin_t + 
             k * k_dot_v * (1 - cos_t))

    # 5. 平移回世界座標
    C_new = v_new + A

    return C_new

def compute_H_S(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        x: tensor of shape (B, 1)
    Returns:
        H: tensor of shape (B, 1)
        S: tensor of shape (B, 1)
    """
    # Step 1: theta = asin(x / 2.62)
    theta = torch.asin(x / 2.62)

    # Step 2: length1 = tan(theta) * 0.998
    length1 = torch.tan(theta) * 0.998

    # Step 3: length1_1
    length1_1 = 0.998 / torch.cos(theta) - 1.408

    # Step 3: length2 = sqrt(length1^2 - 1.25^2)
    length2 = torch.sqrt(length1_1 ** 2 + 0.76 ** 2)

    # Step 4: 用 Heron's formula 計算面積 A（三邊 a=1.25, b=length1, c=length2）
    a, b, c = 1.25, length1, length2
    s = (a + b + c) / 2
    A = torch.sqrt(s * (s - a) * (s - b) * (s - c))

    # Step 5: 垂高 H = A * 2 / length1
    H = A * 2 / length1

    # Step 6: 平移 S = sqrt(1.25^2 - H^2)
    S = torch.sqrt(1.25 ** 2 - H ** 2)

    return H, S

def compute_H_S2(x: torch.Tensor):
    """
    根據給定邏輯計算 H 與 S
    Input: x (B, 1)
    Output: H (B, 1), S (B, 1)
    """
    eps = 1e-8 # 防止分母為 0 或 sqrt 出現負值
    
    # 預計算常數
    c1 = 2.62
    c2 = 1.25
    c3 = 0.76
    
    # Length2 = ((2.62/x) * (X-1.25)) – 1.43
    length2 = ((c1 / (x + eps)) * (x - c2)) - 1.43
    
    # Length3 = (x / Sqrt(2.62**2 – x**2)) * Length2
    # 注意：這裡 x 的值必須小於 2.62 否則會產生 NaN
    denom3 = torch.sqrt(torch.clamp(c1**2 - x**2, min=eps))
    length3 = (x / denom3) * length2
    
    # Length4 = sqrt(((2.62/x) * (X-1.25)) **2 - (X-1.25)**2)
    term4_1 = (c1 / (x + eps)) * (x - c2)
    term4_2 = x - c2
    length4 = torch.sqrt(torch.clamp(term4_1**2 - term4_2**2, min=0))
    
    # S = Length4 – ((2.62/x) * Length3)
    s = length4 - ((c1 / (x + eps)) * length3)
    
    # H = sqrt(0.76**2 - Length3**2)
    # 注意：Length3 的絕對值必須小於 0.76
    h = torch.sqrt(torch.clamp(c3**2 - length3**2, min=0))
    
    return h, s

# rebuild model from martini to AA
def rebuild2aa(coords_batch, cg_model, output="", device = "cpu"):
    bb_index = get_first_three_indices_flat_list(cg_model['resids']) # need remove
    resname_key = [cg_model['resname'][i] for i in bb_index[::3]]
    bb_coord = [torch.from_numpy(cg_model['coords'][i]) for i in bb_index]
    bb_coord_sidechain = [torch.from_numpy(cg_model['coords'][i+3]) for i in bb_index]
    
    # modification 
    bb_coord_tensor = torch.stack(bb_coord).reshape(-1, 3, 3)
    move_vector = calculate_movement_vector(bb_coord_tensor[:-1,2,:], bb_coord_tensor[1:,0,:])
    bb_coord_tensor[1:,0,:] += move_vector

    #
    # add sidechain (with template)
    sidechain_dict = {
        "A":torch.tensor([[0.158,  0.029,  1.803],  # 'N9' 
                        [0.056,  -0.32,  3.126], # 'C4'
                        [-0.617, -1.206, 5.136], # 'C2'
                        [-0.792, -1.051, 3.841], # 'N3'
                        [1.29,   0.091,  5.156], # 'C6'
                        [2.344,  0.664,  5.846], # 'N6'
                        [0.391,  -0.656, 5.787 ], # 'N1'
                        [1.265,  0.813,  1.672], # 'C8'
                        [1.843,  0.963,  2.828], # 'N7'
                        [1.143,  0.292,  3.773], # 'C5'
                        [10e100,10e100,10e100], # mask
                        [-0.755, -0.367, 0.729] # 'C1''
                        ]),
        "DA":torch.tensor([[0.158,  0.029,  1.803],  # 'N9' 
                        [0.056,  -0.32,  3.126], # 'C4'
                        [-0.617, -1.206, 5.136], # 'C2'
                        [-0.792, -1.051, 3.841], # 'N3'
                        [1.29,   0.091,  5.156], # 'C6'
                        [2.344,  0.664,  5.846], # 'N6'
                        [0.391,  -0.656, 5.787 ], # 'N1'
                        [1.265,  0.813,  1.672], # 'C8'
                        [1.843,  0.963,  2.828], # 'N7'
                        [1.143,  0.292,  3.773], # 'C5'
                        [10e100,10e100,10e100], # mask
                        [-0.755, -0.367, 0.729] # 'C1''
                        ]),
        "C":torch.tensor([[-0.036, -0.47,  2.453 ], # 'N1' 
                        [0.087,  -1.399, 3.442], # 'C6'
                        [1.467,  0.945,  3.535], # 'N3'
                        [0.652,  0.683,  2.514], # 'C2'
                        [0.529,  1.504,  1.62], # 'O2'
                        [0.916,  -1.151, 4.483], # 'C5'
                        [1.62,   0.07,   4.52], # 'C4'
                        [2.464,  0.35,   5.569 ], # 'N4'
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [-0.924, -0.729, 1.317 ] # 'C1''
                        ]),
        "DC":torch.tensor([[-0.036, -0.47,  2.453 ], # 'N1' 
                        [0.087,  -1.399, 3.442], # 'C6'
                        [1.467,  0.945,  3.535], # 'N3'
                        [0.652,  0.683,  2.514], # 'C2'
                        [0.529,  1.504,  1.62], # 'O2'
                        [0.916,  -1.151, 4.483], # 'C5'
                        [1.62,   0.07,   4.52], # 'C4'
                        [2.464,  0.35,   5.569 ], # 'N4'
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [-0.924, -0.729, 1.317 ] # 'C1''
                        ]),
        "G":torch.tensor([[-0.297, 0.162,  -1.534], # 'N9'
                            [-0.226, -0.134, -2.868], # 'C4'
                            [0.459,  -0.934, -4.923], # 'C2'
                            [0.649,  -0.8,   -3.63], # 'N3'
                            [1.384,  -1.626, -5.664], # 'N2'
                            [-1.556, 0.279,  -4.846], # 'C6'
                            [-2.534, 0.755,  -5.397], # 'O6'
                            [-0.626, -0.401, -5.551], # 'N1'
                            [-1.44,  0.88,   -1.334], # 'C8'
                            [-2.066, 1.037,  -2.464], # 'N7'
                            [-1.364, 0.431,  -3.453], # 'C5'
                            [0.675,  -0.22,  -0.507] # 'C1''
                            ]), 
        "DG":torch.tensor([[-0.297, 0.162,  -1.534], # 'N9'
                            [-0.226, -0.134, -2.868], # 'C4'
                            [0.459,  -0.934, -4.923], # 'C2'
                            [0.649,  -0.8,   -3.63], # 'N3'
                            [1.384,  -1.626, -5.664], # 'N2'
                            [-1.556, 0.279,  -4.846], # 'C6'
                            [-2.534, 0.755,  -5.397], # 'O6'
                            [-0.626, -0.401, -5.551], # 'N1'
                            [-1.44,  0.88,   -1.334], # 'C8'
                            [-2.066, 1.037,  -2.464], # 'N7'
                            [-1.364, 0.431,  -3.453], # 'C5'
                            [0.675,  -0.22,  -0.507] # 'C1''
                            ]),
        "U":torch.tensor([[0.028,  0.464,  2.451], # 'N1' 
                        [-0.07,  1.384,  3.459], # 'C6'
                        [-1.515, -0.936, 3.517], # 'N3'
                        [-0.69,  -0.671, 2.486], # 'C2'
                        [-0.587, -1.474, 1.58], # 'O2'
                        [-0.894, 1.146,  4.502], # 'C5'
                        [-1.641, -0.055, 4.53 ], # 'C4'
                        [-2.391, -0.292, 5.46], # 'O4'
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [0.922,  0.723,  1.319] # 'C1''
                        ]), 
        "DT":torch.tensor([[1.164,  -2.047, 0.989], # 'N1' 
                            [-0.013, -2.784, 0.958], # 'C6'
                            [2.333,  -2.544, 0.374], # 'C2'
                            [3.41,   -1.945, 0.363], # 'O2'
                            [2.194,  -3.793, -0.24], # 'N3'
                            [1.047,  -4.57,  -0.3], # 'C4'
                            [0.995,  -5.663, -0.857], # 'O4'
                            [-0.143, -3.98,  0.369], # 'C5'
                            [-1.42,  -4.757, 0.347], # 'C5M / C7'
                            [10e100,10e100,10e100], # mask
                            [10e100,10e100,10e100], # mask
                            [1.157,  -0.778, 1.657], # 'C1''
                            ])
    }
    #
    sidechain_align_dict = {
        "A": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
        "DA": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
        "C": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
        "DC": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
        "G": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
        "DG": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
        "U": torch.stack([torch.mean(sidechain_dict["U"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["U"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["U"][[5,6,7],:],dim = 0),]),
        "DT": torch.stack([torch.mean(sidechain_dict["DT"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["DT"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["DT"][[5,6,7,8],:],dim = 0),])
    }
    #
    sidechain_align_tensor = torch.stack([sidechain_align_dict[x] for x in resname_key])
    sidechain_tensor = torch.stack([sidechain_dict[x] for x in resname_key])
    cg_align_tensor = torch.stack(bb_coord_sidechain).reshape(-1,3,3)
    #
    rotation_init, translation_init  = kabsch_batch(sidechain_align_tensor, cg_align_tensor) # -> (l, 3, 3)
    sidechain_coord_alignment =  (rotation_init @ sidechain_tensor.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
    
    # C1' align
    bb_coord_tensor[:,0,:] = sidechain_coord_alignment[:,-1,:]
    #
    # sugar alignment (C1'-BB2-BB3)
    first_coord = coords_batch[:, 7, :]
    second_coord = coords_batch[:, [2, 3, 4], :].mean(dim=1, keepdim=True)
    third_coord = coords_batch[:, [5, 6, 7], :].mean(dim=1, keepdim=True)
    pesudo_tensor = torch.cat((first_coord.unsqueeze(1), second_coord, third_coord), dim=1)
    rotation_init, translation_init  = kabsch_batch(pesudo_tensor, (bb_coord_tensor).to(device)) # -> (l, 3, 3)
    #
    coord_alignment =  (rotation_init @ coords_batch.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
    #
    # optimization processing (delta torsion)
    error_p = torch.where((compute_bond_angle_degrees(coord_alignment[:-1,4,:],coord_alignment[:-1,5,:],coord_alignment[1:,0,:]) < 90))[0]
    coord_alignment[error_p + 1, 0, :] = rotate_point_axis(coord_alignment[error_p,5,:], coord_alignment[error_p+1,1,:], coord_alignment[error_p+1,0,:])

    # optimization processing (P - similar triangles)
    cross_index = torch.where(torch.linalg.norm(coord_alignment[:-1,5,:]- coord_alignment[1:,2,:], dim=1) < 5)[0]
    new_p = move_points_batch(coord_alignment[:-1,5,:][cross_index,:], coord_alignment[1:,2,:][cross_index,:], coord_alignment[1:,0,:][cross_index,:], target_dist=2.62, ratio=0.5)
    coord_alignment[1:,0,:][cross_index,:] = new_p

    print(coord_alignment.shape[0])
    #
    if True:
        # optimization processing (O3', O5' - similar triangles) project to AB by ratio
        O3PO5_space = torch.zeros(coord_alignment.shape[0]-1, 5, 3)
        distance_v = coord_alignment[1:,2,:] - coord_alignment[:-1,5,:]
        O3PO5_space[:,1,0] = torch.linalg.norm(distance_v, dim=1)
        O3PO5_space[:,2,0] = O3PO5_space[:,1,0] / 2
        O3PO5_space[:,2,1] = torch.sqrt(2.62**2 - O3PO5_space[:,2,0]**2)
        # 
        H_, S_ = compute_H_S(O3PO5_space[:,1,0]/2)
        # cross chain
        cross_chain_mask = torch.where(torch.isnan(H_) == False)[0]
        #
        # ignore chain
        # 
        O3PO5_space[:,3,1] = O3PO5_space[:,2,1] - 0.998
        O3PO5_space[:,4,1] = O3PO5_space[:,2,1] - 0.998
        #
        O3PO5_space[:,3,0] = O3PO5_space[:,2,0] - S_
        O3PO5_space[:,4,0] = O3PO5_space[:,2,0] + S_
        #
        O3PO5_space[:,3,2] = H_
        O3PO5_space[:,4,2] = - H_
        #        
        pesudo_tensor_o3o5 = torch.cat((coord_alignment[:-1,5,:][cross_chain_mask,:].unsqueeze(1), coord_alignment[1:,2,:][cross_chain_mask,:].unsqueeze(1), coord_alignment[1:,0,:][cross_chain_mask,:].unsqueeze(1)), dim=1)
        rotation_o3o5, translation_o3o5 = kabsch_batch(O3PO5_space[:,:3,:][cross_chain_mask,:,:], pesudo_tensor_o3o5)
        new_o3o5 =  (rotation_o3o5 @ O3PO5_space[:,-2:,:][cross_chain_mask,:,:].permute(0, 2, 1)).permute(0, 2, 1) + translation_o3o5.unsqueeze(1)
        
        coord_alignment[:-1, 8, :][cross_chain_mask,:] = new_o3o5[:,0,:]
        coord_alignment[1:, 1, :][cross_chain_mask,:] = new_o3o5[:,1,:]

        # check clash (O5'-C5'-C4')
        error_o5 = torch.where((compute_bond_angle_degrees(coord_alignment[1:,1,:],coord_alignment[1:,2,:],coord_alignment[1:,4,:]) > 145))[0]
        if len(error_o5) != 0:
            # nan exist then pass
            try:
                O3PO5_space = torch.zeros(len(error_o5), 5, 3)
                O3PO5_space[:,1,0] = torch.linalg.norm(distance_v[error_o5,:], dim=1)
                O3PO5_space[:,2,0] = O3PO5_space[:,1,0] / 2
                O3PO5_space[:,2,1] = torch.sqrt(2.62**2 - O3PO5_space[:,2,0]**2)
                #
                H_, S_ = compute_H_S2(O3PO5_space[:,1,0]/2)
                O3PO5_space[:,3,1] = S_
                O3PO5_space[:,4,1] = S_
                #
                O3PO5_space[:,3,0] = O3PO5_space[:,2,0] - 1.25
                O3PO5_space[:,4,0] = O3PO5_space[:,2,0] + 1.25
                #
                O3PO5_space[:,3,2] = H_
                O3PO5_space[:,4,2] = H_
                #
                pesudo_tensor_o3o5 = torch.cat((coord_alignment[:-1,5,:].unsqueeze(1), coord_alignment[1:,2,:].unsqueeze(1), coord_alignment[1:,0,:].unsqueeze(1)), dim=1)
                rotation_o3o5, translation_o3o5 = kabsch_batch(O3PO5_space[:,:3,:], pesudo_tensor_o3o5[error_o5, :, :])
                new_o3o5 =  (rotation_o3o5 @ O3PO5_space[:,-2:,:].permute(0, 2, 1)).permute(0, 2, 1) + translation_o3o5.unsqueeze(1)
                #
                coord_alignment[error_o5, 8, :] = new_o3o5[:,0,:]
                coord_alignment[error_o5 + 1, 1, :] = new_o3o5[:,1,:]
            except:
                pass

        # check clash (loop)
        loop_conf = torch.where((calculate_torsion_angle(coord_alignment[:-1,4,:], coord_alignment[:-1,5,:],coord_alignment[1:,0,:], coord_alignment[1:,2,:])> 100))[0]
        if len(loop_conf) != 0:
            #coord_alignment[loop_conf, 8, :] = rotate_point_axis(coord_alignment[loop_conf,5,:], coord_alignment[loop_conf+1,0,:], coord_alignment[loop_conf,8,:], 45)
            coord_alignment[loop_conf+1, 1, :] = rotate_point_axis(coord_alignment[loop_conf+1,0,:], coord_alignment[loop_conf+1,2,:], coord_alignment[loop_conf+1,1,:], 90)


    # concat backbone and sidechain
    coord_alignment_ = torch.cat([coord_alignment, sidechain_coord_alignment[:,:-1,:]], dim = 1)
    #
    new_coords = coord_alignment_.reshape(-1, 3)
    mask = (abs(new_coords) < 1e8).any(dim=1)
    new_coords = new_coords[mask]
    #
    # writefile
    if output!="":
        # build info list
        total_key_index = {
            "A": {
                "resids": np.array([1] *19),
                "resname": ["A"] * 19,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "DA": {
                "resids": np.array([1] *19),
                "resname": ["DA"] * 19,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "C": {
                "resids": np.array([1] *17),
                "resname": ["C"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "DC": {
                "resids": np.array([1] *17),
                "resname": ["DC"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "G": {
                "resids": np.array([1] *20),
                "resname": ["G"] * 20,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "DG": {
                "resids": np.array([1] *20),
                "resname": ["DG"] * 20,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "U": {
                "resids": np.array([1] *17),
                "resname": ["U"] * 17,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'O4']
            },
            "DT": {
                "resids": np.array([1] *18),
                "resname": ["DT"] * 18,
                "atom_list": ["P", "O5\'", "C5\'", "O4\'", "C4\'", "C3\'", "C2\'", "C1\'", "O3\'",
                            'N1', 'C6', 'C2', 'O2', 'N3', 'C4', 'O4', 'C5', 'C5M']
            }

        }
        resname_key_list = []
        types_list = []
        resids_list = []
        for i in range(len(resname_key)):
            resname_key_list += total_key_index[resname_key[i]]["resname"]
            types_list += total_key_index[resname_key[i]]["atom_list"]
            resids_list += list(total_key_index[resname_key[i]]["resids"]*(i+1))

        #
        print(f"output file with: {output}")
        #file_name = (output.split("/")[-1]).split(".")[0]
        file_name = output.split(".pdb")[0]
        with open(file_name+".pdb", "w") as f:
                for i in range(len(new_coords)):
                    line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                        serial=i+1,
                        name=types_list[i],
                        resName=resname_key_list[i],
                        chainID="A",
                        resSeq=resids_list[i],
                        x=new_coords[i][0],
                        y=new_coords[i][1],
                        z=new_coords[i][2],
                        occupancy=1.00,
                        bFactor=0.00,
                        element="A"
                    )
                    f.write(line + "\n")
        #

        gen = PsfGen(output="/dev/null")  # Suppress output since there's too much
        gen.read_topology("top_all36_na.rtf")

        # Set up name
        gen.alias_residue(top_resname="ADE", pdb_resname="A")
        gen.alias_residue(top_resname="GUA", pdb_resname="G")
        gen.alias_residue(top_resname="CYT", pdb_resname="C")
        gen.alias_residue(top_resname="URA", pdb_resname="U")
        gen.alias_residue(top_resname="ADE", pdb_resname="DA")
        gen.alias_residue(top_resname="GUA", pdb_resname="DG")
        gen.alias_residue(top_resname="CYT", pdb_resname="DC")
        gen.alias_residue(top_resname="THY", pdb_resname="DT")

        # Read protein
        if "DT" in resname_key_list:
            gen.add_segment(segid="A", pdbfile=file_name+".pdb")
            uniq_resid = list(set(resids_list))
            for i in uniq_resid:
                target = [("A",str(i))]
                gen.patch(patchname='DEO5', targets = target) 
        else:
            gen.add_segment(segid="A", pdbfile=file_name+".pdb")
            #gen.add_segment(segid="A", pdbfile=file_name+".pdb", first = "5TER", last = "3TER")
        gen.read_coords(segid="A", filename=file_name+".pdb")

        # Regenerate
        gen.regenerate_angles()
        gen.regenerate_dihedrals()
        gen.guess_coords()

        # Write
        gen.write_psf(filename=file_name+".psf")
        gen.write_pdb(filename=file_name+".pdb")
        time.sleep(0.5)
    #
    return coord_alignment_


# rebuild model from martini to AA (just based on martini model)
def rebuild2aa_test(coords_batch, cg_model, output = ""):
    bb_index = get_first_three_indices_flat_list(cg_model['resids']) # need remove
    resname_key = [cg_model['resname'][i] for i in bb_index[::3]]
    #resids_key = [cg_model['resids'][i] for i in bb_index[::3]]
    bb_coord = [torch.from_numpy(cg_model['coords'][i]) for i in bb_index]
    bb_coord_sidechain = [torch.from_numpy(cg_model['coords'][i+3]) for i in bb_index]
    bb_coord_tensor = torch.stack(bb_coord).reshape(-1, 3, 3)

    # move to predict position
    coords_batch[:,[0,1,2,3,10],:] += bb_coord_tensor[:,0,:].unsqueeze(1)
    coords_batch[:,[4,5,6],:] += bb_coord_tensor[:,1,:].unsqueeze(1)
    coords_batch[:,[7, 8, 9],:] += bb_coord_tensor[:,2,:].unsqueeze(1)
     
    # correct P-group
    #coords_batch[:,[0,1,2,3,10],:] += (bb_coord_tensor[:,0,:].unsqueeze(1) - torch.mean(coords_batch[:,[0,1,2,3,10],:], dim=1).unsqueeze(1))

    # check terminal 
    residue_distance = torch.linalg.norm(coords_batch[1:,5,:] - coords_batch[:-1,5,:], dim=1)
    internal_terminal = torch.where(residue_distance >= 10)[0]

    # correct indicate
    coords_batch[:-1,10,:] = coords_batch[1:,10,:]

    # internal terminal
    if len(internal_terminal) != 0:
        coords_batch[internal_terminal,10,:] = calculate_next_atom_coords_batch_torch(
        coords_batch[internal_terminal,4,:],
        coords_batch[internal_terminal,5,:],
        coords_batch[internal_terminal,7,:], 
        torch.tensor([[1.4212]]).repeat(len(internal_terminal),1), 
        torch.tensor([[115.12]]).repeat(len(internal_terminal),1), 
        torch.tensor([[140.00+90]]).repeat(len(internal_terminal),1)).squeeze(1)

    # global terminal
    '''
    coords_batch[-1,10,:]= calculate_next_atom_coords_batch_torch(
                coords_batch[-1,4,:],
                coords_batch[-1,5,:],
                coords_batch[-1,7,:], torch.tensor([[1.4212]]), torch.tensor([[115.12]]), torch.tensor([[140.00+90]]))
    '''
    #
    # add sidechain (with template)
    sidechain_dict = {
        "A":torch.tensor([[0.158,  0.029,  1.803],  # 'N9' 
                        [0.056,  -0.32,  3.126], # 'C4'
                        [-0.617, -1.206, 5.136], # 'C2'
                        [-0.792, -1.051, 3.841], # 'N3'
                        [1.29,   0.091,  5.156], # 'C6'
                        [2.344,  0.664,  5.846], # 'N6'
                        [0.391,  -0.656, 5.787 ], # 'N1'
                        [1.265,  0.813,  1.672], # 'C8'
                        [1.843,  0.963,  2.828], # 'N7'
                        [1.143,  0.292,  3.773], # 'C5'
                        [10e100,10e100,10e100], # mask
                        [-0.755, -0.367, 0.729] # 'C1''
                        ]),
        "DA":torch.tensor([[0.158,  0.029,  1.803],  # 'N9' 
                        [0.056,  -0.32,  3.126], # 'C4'
                        [-0.617, -1.206, 5.136], # 'C2'
                        [-0.792, -1.051, 3.841], # 'N3'
                        [1.29,   0.091,  5.156], # 'C6'
                        [2.344,  0.664,  5.846], # 'N6'
                        [0.391,  -0.656, 5.787 ], # 'N1'
                        [1.265,  0.813,  1.672], # 'C8'
                        [1.843,  0.963,  2.828], # 'N7'
                        [1.143,  0.292,  3.773], # 'C5'
                        [10e100,10e100,10e100], # mask
                        [-0.755, -0.367, 0.729] # 'C1''
                        ]),
        "C":torch.tensor([[-0.036, -0.47,  2.453 ], # 'N1' 
                        [0.087,  -1.399, 3.442], # 'C6'
                        [1.467,  0.945,  3.535], # 'N3'
                        [0.652,  0.683,  2.514], # 'C2'
                        [0.529,  1.504,  1.62], # 'O2'
                        [0.916,  -1.151, 4.483], # 'C5'
                        [1.62,   0.07,   4.52], # 'C4'
                        [2.464,  0.35,   5.569 ], # 'N4'
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [-0.924, -0.729, 1.317 ] # 'C1''
                        ]),
        "DC":torch.tensor([[-0.036, -0.47,  2.453 ], # 'N1' 
                        [0.087,  -1.399, 3.442], # 'C6'
                        [1.467,  0.945,  3.535], # 'N3'
                        [0.652,  0.683,  2.514], # 'C2'
                        [0.529,  1.504,  1.62], # 'O2'
                        [0.916,  -1.151, 4.483], # 'C5'
                        [1.62,   0.07,   4.52], # 'C4'
                        [2.464,  0.35,   5.569 ], # 'N4'
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [-0.924, -0.729, 1.317 ] # 'C1''
                        ]),
        "G":torch.tensor([[-0.297, 0.162,  -1.534], # 'N9'
                            [-0.226, -0.134, -2.868], # 'C4'
                            [0.459,  -0.934, -4.923], # 'C2'
                            [0.649,  -0.8,   -3.63], # 'N3'
                            [1.384,  -1.626, -5.664], # 'N2'
                            [-1.556, 0.279,  -4.846], # 'C6'
                            [-2.534, 0.755,  -5.397], # 'O6'
                            [-0.626, -0.401, -5.551], # 'N1'
                            [-1.44,  0.88,   -1.334], # 'C8'
                            [-2.066, 1.037,  -2.464], # 'N7'
                            [-1.364, 0.431,  -3.453], # 'C5'
                            [0.675,  -0.22,  -0.507] # 'C1''
                            ]), 
        "DG":torch.tensor([[-0.297, 0.162,  -1.534], # 'N9'
                            [-0.226, -0.134, -2.868], # 'C4'
                            [0.459,  -0.934, -4.923], # 'C2'
                            [0.649,  -0.8,   -3.63], # 'N3'
                            [1.384,  -1.626, -5.664], # 'N2'
                            [-1.556, 0.279,  -4.846], # 'C6'
                            [-2.534, 0.755,  -5.397], # 'O6'
                            [-0.626, -0.401, -5.551], # 'N1'
                            [-1.44,  0.88,   -1.334], # 'C8'
                            [-2.066, 1.037,  -2.464], # 'N7'
                            [-1.364, 0.431,  -3.453], # 'C5'
                            [0.675,  -0.22,  -0.507] # 'C1''
                            ]),
        "U":torch.tensor([[0.028,  0.464,  2.451], # 'N1' 
                        [-0.07,  1.384,  3.459], # 'C6'
                        [-1.515, -0.936, 3.517], # 'N3'
                        [-0.69,  -0.671, 2.486], # 'C2'
                        [-0.587, -1.474, 1.58], # 'O2'
                        [-0.894, 1.146,  4.502], # 'C5'
                        [-1.641, -0.055, 4.53 ], # 'C4'
                        [-2.391, -0.292, 5.46], # 'O4'
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [10e100,10e100,10e100], # mask
                        [0.922,  0.723,  1.319] # 'C1''
                        ]), 
        "DT":torch.tensor([[1.164,  -2.047, 0.989], # 'N1' 
                            [-0.013, -2.784, 0.958], # 'C6'
                            [2.333,  -2.544, 0.374], # 'C2'
                            [3.41,   -1.945, 0.363], # 'O2'
                            [2.194,  -3.793, -0.24], # 'N3'
                            [1.047,  -4.57,  -0.3], # 'C4'
                            [0.995,  -5.663, -0.857], # 'O4'
                            [-0.143, -3.98,  0.369], # 'C5'
                            [-1.42,  -4.757, 0.347], # 'C5M / C7'
                            [10e100,10e100,10e100], # mask
                            [10e100,10e100,10e100], # mask
                            [1.157,  -0.778, 1.657], # 'C1''
                            ])
    }
    #
    sidechain_align_dict = {
        "A": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
        "DA": torch.stack([torch.mean(sidechain_dict["A"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[2,3],:],dim = 0),
                        torch.mean(sidechain_dict["A"][[4,5,6],:],dim = 0),]),
        "C": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
        "DC": torch.stack([torch.mean(sidechain_dict["C"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["C"][[5,6,7],:],dim = 0),]),
        "G": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
        "DG": torch.stack([torch.mean(sidechain_dict["G"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["G"][[5,6,7],:],dim = 0),]),
        "U": torch.stack([torch.mean(sidechain_dict["U"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["U"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["U"][[5,6,7],:],dim = 0),]),
        "DT": torch.stack([torch.mean(sidechain_dict["DT"][[0,1],:],dim = 0),
                        torch.mean(sidechain_dict["DT"][[2,3,4],:],dim = 0),
                        torch.mean(sidechain_dict["DT"][[5,6,7,8],:],dim = 0),])
    }
    #
    sidechain_align_tensor = torch.stack([sidechain_align_dict[x] for x in resname_key])
    sidechain_tensor = torch.stack([sidechain_dict[x] for x in resname_key])
    cg_align_tensor = torch.stack(bb_coord_sidechain).reshape(-1,3,3)
    #
    rotation_init, translation_init  = kabsch_batch(sidechain_align_tensor, cg_align_tensor) # -> (l, 3, 3)
    sidechain_coord_alignment =  (rotation_init @ sidechain_tensor.permute(0, 2, 1)).permute(0, 2, 1) + translation_init.unsqueeze(1)
    
    # C1' align
    #bb_coord_tensor[:,0,:] = sidechain_coord_alignment[:,-1,:]

    # cancat bb and sc
    coord_alignment_ = torch.cat([coords_batch, sidechain_coord_alignment[:,:-1,:]], dim = 1)
    #
    new_coords = coord_alignment_.reshape(-1, 3)
    mask = (abs(new_coords) < 1e8).any(dim=1)
    new_coords = new_coords[mask]
    #
    # writefile
    if output!="":
        # build info list
        total_key_index = {
            "A": {
                "resids": np.array([1] *21),
                "resname": ["A"] * 21,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "DA": {
                "resids": np.array([1] *21),
                "resname": ["DA"] * 21,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N9', 'C4', 'C2', 'N3', 'C6', 'N6', 'N1', 'C8', 'N7', 'C5']
            },
            "C": {
                "resids": np.array([1] *19),
                "resname": ["C"] * 19,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "DC": {
                "resids": np.array([1] *19),
                "resname": ["DC"] * 19,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'N4']
            },
            "G": {
                "resids": np.array([1] *22),
                "resname": ["G"] * 22,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "DG": {
                "resids": np.array([1] *22),
                "resname": ["DG"] * 22,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N9', 'C4', 'C2', 'N3', 'N2', 'C6', 'O6', 'N1', 'C8', 'N7', 'C5']
            },
            "U": {
                "resids": np.array([1] *19),
                "resname": ["U"] * 19,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N1', 'C6', 'N3', 'C2', 'O2', 'C5', 'C4', 'O4']
            },
            "DT": {
                "resids": np.array([1] *20),
                "resname": ["DT"] * 20,
                "atom_list": ["P", "O1P", "O2P", "O5\'", "C5\'", "C4\'", "O4\'", "C3\'", "C2\'", "C1\'", "O3\'", 
                            'N1', 'C6', 'C2', 'O2', 'N3', 'C4', 'O4', 'C5', 'C5M']
            }

        }
        resname_key_list = []
        types_list = []
        resids_list = []
        for i in range(len(resname_key)):
            resname_key_list += total_key_index[resname_key[i]]["resname"]
            types_list += total_key_index[resname_key[i]]["atom_list"]
            resids_list += list(total_key_index[resname_key[i]]["resids"]*(i+1))

        #
        print(f"output file with: {output}")
        #file_name = (output.split("/")[-1]).split(".")[0]
        file_name = output.split(".pdb")[0]
        with open(file_name+".pdb", "w") as f:
                for i in range(len(new_coords)):
                    line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                        serial=i+1,
                        name=types_list[i],
                        resName=resname_key_list[i],
                        chainID="A",
                        resSeq=resids_list[i],
                        x=new_coords[i][0],
                        y=new_coords[i][1],
                        z=new_coords[i][2],
                        occupancy=1.00,
                        bFactor=0.00,
                        element="A"
                    )
                    f.write(line + "\n")
        #

        gen = PsfGen(output="/dev/null")  # Suppress output since there's too much
        gen.read_topology("top_all36_na.rtf")

        # Set up name
        gen.alias_residue(top_resname="ADE", pdb_resname="A")
        gen.alias_residue(top_resname="GUA", pdb_resname="G")
        gen.alias_residue(top_resname="CYT", pdb_resname="C")
        gen.alias_residue(top_resname="URA", pdb_resname="U")
        gen.alias_residue(top_resname="ADE", pdb_resname="DA")
        gen.alias_residue(top_resname="GUA", pdb_resname="DG")
        gen.alias_residue(top_resname="CYT", pdb_resname="DC")
        gen.alias_residue(top_resname="THY", pdb_resname="DT")

        # Read protein
        if "DT" in resname_key_list:
            gen.add_segment(segid="A", pdbfile=file_name+".pdb")
            uniq_resid = list(set(resids_list))
            for i in uniq_resid:
                target = [("A",str(i))]
                gen.patch(patchname='DEO5', targets = target) 
        else:
            gen.add_segment(segid="A", pdbfile=file_name+".pdb")
            #gen.add_segment(segid="A", pdbfile=file_name+".pdb", first = "5TER", last = "3TER")
        gen.read_coords(segid="A", filename=file_name+".pdb")

        # Regenerate
        gen.regenerate_angles()
        gen.regenerate_dihedrals()
        gen.guess_coords()

        # Write
        gen.write_psf(filename=file_name+".psf")
        gen.write_pdb(filename=file_name+".pdb")
        time.sleep(0.5)
    #


if __name__=="__main__":
    from dataloader import (
    NucleotideDatasetPredictionCG_file,
    )

    j = NucleotideDatasetPredictionCG_file("./RNA_cg/test_martini/1A1T_B.pdb")
    data = j.__getitem__(0)
    batch_graph_valid = data['graph']
    cg_model = data['cg_data']

    
    #rebuild2aa_rule(cg_model)

    