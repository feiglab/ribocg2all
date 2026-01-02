import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import random
import numpy as np
import dgl
import math

# structure_predictor (transformers-based)
class structure_predictor(nn.Module):
    def __init__(self, input_dim, n_atoms, nhead = 8, nhid = 128, nlayers = 5, dropout=0.2):
        super().__init__()
        self.n_atoms = n_atoms
        output_dim = n_atoms * 3
        #self.encoder = nn.Linear(input_dim, nhid)
        self.encoder =  nn.Sequential(
            nn.Linear(input_dim, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            #nn.Linear(nhid, nhid),
            #nn.ELU(),
            #nn.LayerNorm(nhid),
            #nn.Linear(nhid, nhid),
            #nn.ELU()
        )
        
        # Transformer 編碼器層
        encoder_layers = TransformerEncoderLayer(d_model=nhid, nhead=nhead, dim_feedforward=nhid, dropout=dropout, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        
        # 輸出層，將 Transformer 的輸出映射到最終的座標維度
        #self.decoder = nn.Linear(nhid, output_dim)
        self.decoder =  nn.Sequential(
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            #nn.Linear(nhid, nhid),
            #nn.ELU(),
            #nn.LayerNorm(nhid),
            nn.Linear(nhid, output_dim),
        )
        
    def forward(self, src):
        # src 的形狀: (batch_size, input_dim)
        
        # 映射到 Transformer 隱藏維度
        src_mapped = self.encoder(src) # 現在形狀為 (batch_size, nhid)
        
        # 將其轉換為 (batch_size, sequence_length=1, feature_dim=nhid)
        src_mapped = src_mapped.unsqueeze(1)
        
        # 直接傳入 Transformer 編碼器，因為現在維度順序是正確的
        output = self.transformer_encoder(src_mapped)
        
        # 將 Transformer 的輸出形狀 (batch_size, 1, nhid) 轉換回 (batch_size, nhid)
        output = output.squeeze(1)
        
        # 傳入解碼器
        final_output = self.decoder(output)

        return final_output.view(src.size()[0], self.n_atoms, 3)

# embedding block (torsion predictor)
class EmbeddingModule(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, mode = "embed"):
        super().__init__()
        #
        if mode == "embed":
            self.use_embedding = True
            self.layer = nn.Embedding(num_embeddings, embedding_dim)
        else:
            self.use_embedding = False
            self.register_buffer("one_hot_encoding", torch.eye(num_embeddings))

    def forward(self, text):
        if self.use_embedding:
            return self.layer(text)
        else:
            return self.one_hot_encoding[text]

# transformer-embedding
class transformer_layer(nn.Module):
    def __init__(self, input_dim1, input_dim2, n_atoms, nhead = 8, nhid = 64, nlayers = 5, dropout=0.2):
        super().__init__()
        self.n_atoms = n_atoms
        self.nhead = nhead
        output_dim = n_atoms * 3
        #self.encoder = nn.Linear(input_dim, nhid)
        self.encoder1 =  nn.Sequential(
            nn.Linear(input_dim1, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, nhid),
            #nn.ELU()
        )
        self.encoder2 =  nn.Sequential(
            nn.Linear(input_dim2, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, nhid),
            #nn.ELU()
        )
        
        # Transformer 編碼器層
        encoder_layers = TransformerEncoderLayer(d_model=2 * nhid, nhead=nhead, dim_feedforward=nhid, dropout=dropout, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        
        # 輸出層，將 Transformer 的輸出映射到最終的座標維度
        #self.decoder = nn.Linear(nhid, output_dim)
        self.decoder =  nn.Sequential(
            nn.Linear(2*nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, output_dim),
            nn.ELU()
        )

        # contact map projection
        self.contact_map = nn.Linear(1,8)
        
    def forward(self, src1, src2, src_mask = None):
        # src 的形狀: (batch_size, input_dim)
        
        # 映射到 Transformer 隱藏維度
        src_mapped1 = self.encoder1(src1) # 現在形狀為 (batch_size, nhid)
        src_mapped2 = self.encoder2(src2)
        src_mapped = torch.cat([src_mapped1, src_mapped2], dim=1)
        
        # 將其轉換為 (batch_size, sequence_length=1, feature_dim=nhid)
        #src_mapped = src_mapped.unsqueeze(1).permute(1, 0, 2)
        src_mapped = src_mapped.unsqueeze(1)

        # 直接傳入 Transformer 編碼器，因為現在維度順序是正確的
        if src_mask != None:
            src_mask = self.contact_map(src_mask.unsqueeze(2)).permute(2,1,0)

        output = self.transformer_encoder(src_mapped, mask = src_mask)
        
        # 將 Transformer 的輸出形狀 (batch_size, 1, nhid) 轉換回 (batch_size, nhid)
        output = output.squeeze(1)

        # 傳入解碼器
        final_output = self.decoder(output)

        return final_output.view(src1.size()[0], self.n_atoms, 3)

# transformer-embedding
class transformer_layer2(nn.Module):
    def __init__(self, input_dim1, input_dim2, n_atoms, nhead = 8, nhid = 64, nlayers = 5, dropout=0.2):
        super().__init__()
        self.n_atoms = n_atoms
        self.nhead = nhead
        output_dim = n_atoms * 3
        #self.encoder = nn.Linear(input_dim, nhid)
        self.encoder1 =  nn.Sequential(
            nn.Linear(input_dim1, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, nhid),
            #nn.ELU()
        )
        self.encoder2 =  nn.Sequential(
            nn.Linear(input_dim2, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, nhid),
            #nn.ELU()
        )
        
        # Transformer 編碼器層
        encoder_layers = TransformerEncoderLayer(d_model=2 * nhid, nhead=nhead, dim_feedforward=nhid, dropout=dropout, batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        
        # 輸出層，將 Transformer 的輸出映射到最終的座標維度
        #self.decoder = nn.Linear(nhid, output_dim)
        self.decoder =  nn.Sequential(
            nn.Linear(2*nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),  
            nn.Linear(nhid, nhid),
            nn.ELU(),
            nn.LayerNorm(nhid),
            nn.Linear(nhid, output_dim),
            nn.ELU()
        )

        # contact map projection
        self.contact_map = nn.Linear(1,8)
        
    def forward(self, src1, src2, src_mask = None):
        # src 的形狀: (batch_size, input_dim)
        
        # 映射到 Transformer 隱藏維度
        src_mapped1 = self.encoder1(src1) # 現在形狀為 (batch_size, nhid)
        src_mapped2 = self.encoder2(src2)
        src_mapped = torch.cat([src_mapped1, src_mapped2], dim=1)
        
        # 將其轉換為 (batch_size, sequence_length=1, feature_dim=nhid)
        src_mapped = src_mapped.unsqueeze(1).permute(1, 0, 2)
        #src_mapped = src_mapped.unsqueeze(1)

        # 直接傳入 Transformer 編碼器，因為現在維度順序是正確的
        if src_mask != None:
            src_mask = self.contact_map(src_mask.unsqueeze(2)).permute(2,1,0)

        output = self.transformer_encoder(src_mapped, mask = src_mask)
        
        # 將 Transformer 的輸出形狀 (batch_size, 1, nhid) 轉換回 (batch_size, nhid)
        output = output.squeeze(0)

        # 傳入解碼器
        final_output = self.decoder(output)

        return final_output.view(src1.size()[0], self.n_atoms, 3)

# ===== sinusoidal time embedding =====
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        t: (B,)  scalar timesteps
        return: (B, dim)
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

# ===== AdaLN-Zero Block =====
class AdaLNZeroBlock(nn.Module):
    def __init__(self, d_model, t_dim, nhead=4):
        super().__init__()
        self.mlp_t = nn.Sequential(
            #nn.SiLU(),
            nn.Linear(t_dim, 6 * d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.proj1 = nn.Linear(3, d_model)

        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x, t, cond):
        """
        x: (B, N, d)
        cond: (B, cond_dim)
        """
        B, N, d = x.shape
        # concat t and cond
        params = self.mlp_t(t)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = params.chunk(6, dim=-1)
        gamma1, beta1, alpha1 = [p.view(B, 1, d) for p in (gamma1, beta1, alpha1)]
        gamma2, beta2, alpha2 = [p.view(B, 1, d) for p in (gamma2, beta2, alpha2)]
        #
        x1 = x
        # --- Attention ---
        h = self.norm1(x)
        h = gamma1 * h + beta1
        attn_out, _ = self.attn(h, h, h)
        x = x + alpha1 * attn_out
        x = x + x1 + self.proj1(cond)
        #
        x2 = x
        # --- FeedForward ---
        h = self.norm2(x)
        h = gamma2 * h + beta2
        ff_out = self.ff(h)
        x = x + alpha2 * ff_out
        return x + x2

class AdaLNZeroBlock_batch(nn.Module):
    def __init__(self, d_model, t_dim, nhead=4):
        super().__init__()
        self.mlp_t = nn.Sequential(
            #nn.SiLU(),
            nn.Linear(t_dim, 6 * d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.proj1 = nn.Linear(21, 128)

        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x, t, cond):
        """
        x: (B, N, d)
        cond: (B, cond_dim)
        """
        B, N, d = x.shape
        # concat t and cond
        params = self.mlp_t(t)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = params.chunk(6, dim=-1)
        gamma1, beta1, alpha1 = [p.view(1, N, d) for p in (gamma1, beta1, alpha1)]
        gamma2, beta2, alpha2 = [p.view(1, N, d) for p in (gamma2, beta2, alpha2)]
        #
        x1 = x
        # --- Attention ---
        h = self.norm1(x)
        h = gamma1 * h + beta1
        attn_out, _ = self.attn(h, h, h)
        x = x + alpha1 * attn_out
        x = x + x1
        x = x + self.proj1(cond)
        #
        x2 = x
        # --- FeedForward ---
        h = self.norm2(x)
        h = gamma2 * h + beta2
        ff_out = self.ff(h)
        x = x + alpha2 * ff_out
        return x + x2

# ===== CGFM =====
class cg2martini(nn.Module):
    def __init__(self, d_model=64, n_layers=8, nhead=8, t_dim=32):
        super().__init__()
        self.transformer_layer = transformer_layer(24, 12, 7)
        self.time_emb = TimeEmbedding(t_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(t_dim, t_dim * 4),
            nn.SiLU(),
            nn.Linear(t_dim * 4, t_dim)
        )

        self.input_proj = nn.Linear(3, d_model)  # map (x_t: 3D coords) to d_model
        self.blocks = nn.ModuleList([
            AdaLNZeroBlock(d_model, t_dim, nhead=nhead)
            for _ in range(n_layers)
        ])
        self.projection = nn.Linear(d_model, 3)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x_t, t, batch, rotate = None):
        #
        t_emb = self.time_proj(self.time_emb(t))  # (B, cond_dim)
        x = self.input_proj(x_t)
        #
        if rotate == None:
            x_c = self.transformer_layer(batch.ndata["node_feat_0"].squeeze(2), batch.ndata["node_feat_1"].view(-1,12))
        else:
            points_rot = torch.einsum('bij,bkj->bki', rotate, batch.ndata["node_feat_1"])
            x_c = self.transformer_layer(batch.ndata["node_feat_0"].squeeze(2), points_rot.reshape(-1,12))
        #
        for blk in self.blocks:
            x = blk(x, t_emb, x_c)
        x = self.final_norm(x)
        #
        return self.projection(x)
    
    def step(self, x_t: torch.Tensor, t_start: torch.Tensor, t_end: torch.Tensor, batch: dgl.DGLGraph, guidance: torch.Tensor = None) -> torch.Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1).unsqueeze(-1)
        t_end = t_end.view(1, 1).expand(x_t.shape[0], 1).unsqueeze(-1)
        #
        # Use midpoint ODE solver
        #return x_t + (t_end - t_start) * self(
        #    x_t + self(x_t, t_start, batch) * (t_end - t_start) / 2,
        #    t_start + (t_end - t_start) / 2, batch
        #)
        if guidance == None:
            return x_t + (t_end - t_start) * self(x_t, t_start, batch)
        else:
            return x_t + (t_end - t_start) * (self(x_t, t_start, batch) + guidance)

class cg2martini_tri(nn.Module):
    def __init__(self, d_model=64, n_layers=8, nhead=8, t_dim=32):
        super().__init__()
        self.transformer_layer = transformer_layer(30, 21, 7)
        self.time_emb = TimeEmbedding(t_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(t_dim, t_dim * 4),
            nn.SiLU(),
            nn.Linear(t_dim * 4, t_dim)
        )

        self.input_proj = nn.Linear(3, d_model)  # map (x_t: 3D coords) to d_model
        self.blocks = nn.ModuleList([
            AdaLNZeroBlock(d_model, t_dim, nhead=nhead)
            for _ in range(n_layers)
        ])
        self.projection = nn.Linear(d_model, 3)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x_t, t, batch, info, rotate = None):
        #
        t_emb = self.time_proj(self.time_emb(t))  # (B, cond_dim)
        x = self.input_proj(x_t)
        tri_info = self.cal_tri(info)
        tri_info_v1, tri_info_v2, tri_info_v3 = self.cal_tri_vec(info)
        #
        if rotate == None:
            x_c = self.transformer_layer(torch.cat([batch.ndata["node_feat_0"].squeeze(2), tri_info], dim=1), 
                                         torch.cat([batch.ndata["node_feat_1"].view(-1,12),tri_info_v1.squeeze(1),tri_info_v2.squeeze(1),tri_info_v3.squeeze(1)],dim=1)
                                         )
        else:
            points_rot = torch.einsum('bij,bkj->bki', rotate, batch.ndata["node_feat_1"])
            points_rot1 = torch.einsum('bij,bkj->bki', rotate, tri_info_v1).squeeze(1)
            points_rot2 = torch.einsum('bij,bkj->bki', rotate, tri_info_v2).squeeze(1)
            points_rot3 = torch.einsum('bij,bkj->bki', rotate, tri_info_v3).squeeze(1)
            #
            x_c = self.transformer_layer(torch.cat([batch.ndata["node_feat_0"].squeeze(2), tri_info], dim=1), 
                                         torch.cat([points_rot.reshape(-1,12),points_rot1,points_rot2,points_rot3], dim=1)    
                                        )
        #
        for blk in self.blocks:
            x = blk(x, t_emb, x_c)
        x = self.final_norm(x)
        #
        return self.projection(x)
    
    def step(self, x_t: torch.Tensor, t_start: torch.Tensor, t_end: torch.Tensor, batch: dgl.DGLGraph, info: torch.Tensor, guidance: torch.Tensor = None) -> torch.Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1).unsqueeze(-1)
        t_end = t_end.view(1, 1).expand(x_t.shape[0], 1).unsqueeze(-1)
        #
        if guidance == None:
            return x_t + (t_end - t_start) * self(x_t, t_start, batch, info)
        else:
            return x_t + (t_end - t_start) * (self(x_t, t_start, batch, info) + guidance)
    #
    def cal_tri(self, info):
        tri_feature = []
        tri_dis = self.neighbor_distances_loop(info)
        tri_anga, tri_angb, tri_angc = self.triangle_angles(tri_dis[:,0].unsqueeze(1), tri_dis[:,1].unsqueeze(1), tri_dis[:,2].unsqueeze(1))
        return torch.cat([tri_dis,tri_anga,tri_angb,tri_angc],dim=1)
    #
    def cal_tri_vec(self, info):
        v1 = info[:,0,:] - info[:,1,:]
        v2 = info[:,1,:] - info[:,2,:]
        v3 = info[:,2,:] - info[:,0,:]
        return v1.unsqueeze(1), v2.unsqueeze(1), v3.unsqueeze(1)
    #
    def triangle_angles(self, a, b, c):
        # 避免浮點誤差造成 cos 超出 [-1, 1]
        def safe_acos(x):
            return torch.acos(torch.clamp(x, -1.0, 1.0))
        
        # 餘弦定理
        A = safe_acos((b**2 + c**2 - a**2) / (2 * b * c))
        B = safe_acos((a**2 + c**2 - b**2) / (2 * a * c))
        C = safe_acos((a**2 + b**2 - c**2) / (2 * a * b))
        
        # 轉為角度（degree）
        A = torch.rad2deg(A)
        B = torch.rad2deg(B)
        C = torch.rad2deg(C)

        return A, B, C
    #
    def neighbor_distances_loop(self, pts):
        # pts: (b, n, 3) — 支援任意點數 n
        b, n, _ = pts.shape

        # 相鄰距離 (P1→P2, P2→P3, ..., P(n-1)→Pn)
        diff_main = pts[:, 1:, :] - pts[:, :-1, :]  # (b, n-1, 3)
        dist_main = torch.norm(diff_main, dim=-1)  # (b, n-1)

        # 首尾距離 (Pn→P1)
        diff_loop = pts[:, 0, :] - pts[:, -1, :]  # (b, 3)
        dist_loop = torch.norm(diff_loop, dim=-1).unsqueeze(1)  # (b, 1)

        # 結合輸出
        dist_all = torch.cat([dist_main, dist_loop], dim=1)  # (b, n)
        return dist_all


class cg2martini_batch(nn.Module):
    def __init__(self, d_model=128, n_layers=8, nhead=8, t_dim=32):
        super().__init__()
        self.transformer_layer2 = transformer_layer2(24, 12, 7)
        self.time_emb = TimeEmbedding(t_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(t_dim, t_dim * 4),
            nn.SiLU(),
            nn.Linear(t_dim * 4, t_dim)
        )

        self.input_proj = nn.Linear(21, d_model)  # map (x_t: 3D coords) to d_model
        self.blocks = nn.ModuleList([
            AdaLNZeroBlock_batch(d_model, t_dim, nhead=nhead)
            for _ in range(n_layers)
        ])
        self.projection = nn.Linear(d_model, 21)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x_t, t, batch, rotate = None):
        #
        t_emb = self.time_proj(self.time_emb(t))  # (B, cond_dim)
        x_t = x_t.reshape(1, -1, 21)
        x = self.input_proj(x_t)
        #
        if rotate == None:
            x_c = self.transformer_layer2(batch.ndata["node_feat_0"].squeeze(2), batch.ndata["node_feat_1"].view(-1,12))
        else:
            points_rot = torch.einsum('bij,bkj->bki', rotate, batch.ndata["node_feat_1"])
            x_c = self.transformer_layer2(batch.ndata["node_feat_0"].squeeze(2), points_rot.reshape(-1,12))
        #
        x_c  = x_c.reshape(1, -1, 21)      

        for blk in self.blocks:
            x = blk(x, t_emb, x_c)
        x = self.final_norm(x)
        x = self.projection(x)
        x = x.reshape(-1, 7, 3)
        #
        return x
    
    def step(self, x_t: torch.Tensor, t_start: torch.Tensor, t_end: torch.Tensor, batch: dgl.DGLGraph) -> torch.Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1).unsqueeze(-1)
        t_end = t_end.view(1, 1).expand(x_t.shape[0], 1).unsqueeze(-1)
        #
        # Use midpoint ODE solver
        #return x_t + (t_end - t_start) * self(
        #    x_t + self(x_t, t_start, batch) * (t_end - t_start) / 2,
        #    t_start + (t_end - t_start) / 2, batch
        #)
        return x_t + (t_end - t_start) * self(x_t, t_start, batch)
    

#-----------------------#
class ThreePointMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )
    
    def forward(self, x):
        return self.net(x)