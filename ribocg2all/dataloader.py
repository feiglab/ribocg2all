from torch.utils.data import Dataset
import MDAnalysis as mda
import traceback
import torch
import os
import numpy as np
from ribocg2all.models import EmbeddingModule, ThreePointMLP
from ribocg2all.build_rigid_structure import calculate_rna_torsion_angles
from ribocg2all.calculate_properties import (get_molecular_geometry_lists, 
                                  calculate_neighbors_within_cutoff,
                                  get_first_three_indices_flat_list,
                                  calculate_bond_properties,
                                  get_graph_edge_index_pairs,
                                  calculate_angles_and_dihedrals,
                                  calculate_angles_and_torsions2,
                                  check_consecutive_unique_values,
                                  calculate_triangle_properties,
                                  transform_points,
                                  calculate_4points_properties)
from ribocg2all.martini_mapping import (martini_mapping, 
                             cg_parser_format,
                             c4_prime_mapping,
                             p_c4_n_mapping)
import gc
import dgl

import random
import numpy as np

def get_absolute_file_paths_listdir(directory_path):
    """
    使用 os.listdir() 獲取指定路徑下所有檔案的絕對路徑。

    Args:
        directory_path (str): 要讀取的資料夾路徑。

    Returns:
        list: 包含所有檔案絕對路徑的列表。
    """
    absolute_file_paths = []
    # 確保路徑存在且是個資料夾
    if not os.path.exists(directory_path):
        print(f"錯誤：路徑 '{directory_path}' 不存在。")
        return absolute_file_paths
    if not os.path.isdir(directory_path):
        print(f"錯誤：路徑 '{directory_path}' 不是一個資料夾。")
        return absolute_file_paths

    for item_name in os.listdir(directory_path):
        # 組合完整路徑
        full_path = os.path.join(directory_path, item_name)
        # 檢查是否為檔案
        if os.path.isfile(full_path):
            # 獲取絕對路徑並添加到列表
            absolute_file_paths.append(os.path.abspath(full_path))
    return absolute_file_paths

# load nucleotide predict dataset (for martini only)
class NucleotideDatasetPredictionCG(Dataset):
    def __init__(self, path, num_embed:int = 4, embed_dim:int = 10, embed_mode:str = "embed"):
        self.path = path
        self.NA_table = {"A":0, "C":1, "G":2, "U":3}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.CG_data, self.graph = self.dataset_parser()
    def __len__(self):
        return len(self.CG_data)
        #return self.bb4x.shape[0]

    def __getitem__(self, idx):
        return {
            "cg_data": self.CG_data[idx],
            "graph": self.graph[idx],
        }

    # Nucleotide mapping + input + output
    def dataset_parser(self):
        all_file_list = [self.path]

        for i in all_file_list:
            print(i.split("/")[-1])
            try:
                # CG mapping
                CG_data_bb4 = cg_parser_format(i)
                CG_data_bb4['mol_name'] = i.split("/")[-1]
                #
                # build input (get from CG model - BB1, BB2, BB3)
                bb_index = get_first_three_indices_flat_list(CG_data_bb4['resids'])
                resname_key = [self.NA_table[CG_data_bb4['resname'][i]] for i in bb_index[::3]]
                #check_continue = check_consecutive_unique_values(CG_data_bb4['resids'])
                #
                # 4-bead feature 
                bb_index_bb4 = get_first_three_indices_flat_list(CG_data_bb4['resids'])
                bb_coord_bb4 = [CG_data_bb4['coords'][i] for i in bb_index_bb4]
                bb4_feature = []
                for ck_ in range(int(len(bb_index_bb4)/3)):
                    try:
                        bb4_feature.append(calculate_4points_properties(bb_coord_bb4[ck_*3:ck_*3+4]))
                    except:
                        terminal = ck_ - 1
                        bb4_feature.append(calculate_4points_properties(bb_coord_bb4[terminal*3:terminal*3+4]))

            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")

        return [CG_data_bb4], [torch.stack(bb4_feature).float()]

# load nucleotide predict dataset (for all cases)
class NucleotideDatasetPredictionCGFM(Dataset):
    def __init__(self, path, cgmode:str="com", num_embed:int = 4, embed_dim:int = 10, embed_mode:str = "embed"):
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
        self.path = path
        self.NA_table = {"A":0, "C":1, "G":2, "U":3}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.cgmode = cgmode
        self.CG_data, self.graph = self.dataset_parser()
        
    def __len__(self):
        return len(self.CG_data)
        #return self.bb4x.shape[0]

    def __getitem__(self, idx):
        return {
            "cg_data": self.CG_data[idx],
            "graph": self.graph[idx],
        }

    # Nucleotide mapping + input + output
    def dataset_parser(self):
        #all_file_list = get_absolute_file_paths_listdir(self.path)
        all_graph = []
        global_label_s = []
        global_label_v = []
        cg_model = []
        all_bb4_feature = []
        all_bb4_label = []

        for i in [self.path]:
            print(i.split("/")[-1])
            try:
                # CG mapping
                if self.cgmode == "com":
                    CG_data = cg_parser_format(i)
                    resname_key = [self.NA_table[i] for i in CG_data['resname']] 
                elif self.cgmode == "pc4pn":
                    CG_data = cg_parser_format(i)
                    bb_index = get_first_three_indices_flat_list(CG_data['resids'])
                    resname_key = [self.NA_table[CG_data['resname'][i]] for i in bb_index[::3]] 
                elif self.cgmode == "c4p":
                    CG_data = cg_parser_format(i)
                    resname_key = [self.NA_table[i] for i in CG_data['resname']]
                elif self.cgmode == "p":
                    CG_data = cg_parser_format(i)
                    resname_key = [self.NA_table[i] for i in CG_data['resname']] 
                elif self.cgmode == "o3p":
                    CG_data = cg_parser_format(i)
                    resname_key = [self.NA_table[i] for i in CG_data['resname']]  
                elif self.cgmode == "c3p":
                    CG_data = cg_parser_format(i)
                    resname_key = [self.NA_table[i] for i in CG_data['resname']]     
                elif self.cgmode == "test":
                    CG_data = cg_parser_format(i)
                    bb_index = get_first_three_indices_flat_list(CG_data['resids'])
                    resname_key = [self.NA_table[CG_data['resname'][i]] for i in bb_index[::3]]

                #
                # build input (get from CG model - BB1, BB2, BB3)
                check_continue = check_consecutive_unique_values(CG_data['resids'])
                #
                if check_continue == False:
                    raise ValueError("missing part")
                #
                coord_key = []

                # for center of mass
                uni_resid = sorted(list(set(CG_data['resids'])))
                for ci_ in uni_resid:
                    indices = [i for i, v in enumerate(CG_data['resids']) if v == ci_]

                    coord_key.append(np.mean(CG_data['coords'][indices], axis = 0))
                #
                ## geomertic parameter - bond (4) + angle (1) + torsion (8)
                angle_list, torsion_list = calculate_angles_and_torsions2(np.array(coord_key))
                angle_list = torch.nn.functional.pad(angle_list, (1, 1), 'constant', 0)
                torsion_list = torch.nn.functional.pad(torsion_list, (3, 3), 'constant', 0)

                angle_list_ = []
                torsion_list_ = []
                for case_i in range(len(coord_key)):
                    angle_list_.append(np.sin(angle_list[case_i]))
                    torsion_list_.append(torch.concatenate([torch.sin(torsion_list[case_i:case_i + 4]), torch.cos(torsion_list[case_i:case_i + 4])]))
                angle_list_ = (torch.stack(angle_list_)).unsqueeze(1)
                torsion_list_ = torch.stack(torsion_list_)

                ## contact number (1)
                _, contact_list = calculate_neighbors_within_cutoff(coord_key,10)
                contact_list = contact_list.unsqueeze(1)

                ## bond scale and vector - scale (4), vector (12)
                bond_scale, bond_vector = calculate_bond_properties(coord_key)


                ## residue embed (20)
                embed_vector = self.embed_model(torch.tensor(resname_key))

                ## edge index and edge embed
                #edge_scale, edge_index = get_graph_edge_index_pairs(_)

                ## build graph 
                tensor_list = [torch.from_numpy(arr) for arr in coord_key]
                pos = torch.stack(tensor_list)
                graph = dgl.radius_graph(pos, 10)
                edge_src, edge_dst = graph.edges()
                graph.ndata['node_feat_0'] = (torch.cat([embed_vector, bond_scale, angle_list_, torsion_list_, contact_list],dim=1).float()).unsqueeze(2)
                graph.ndata['node_feat_1'] = (bond_vector.float()).view(-1, 4, 3)
                graph.edata['rel_pos'] = pos[edge_dst] - pos[edge_src]
                graph.ndata['com'] = pos
                #
                if torch.isnan(graph.ndata['node_feat_0']).any() == True:
                    print("including nan (node feature)")
                    continue
                #
                u, v = graph.edges()
                index_diff = torch.abs(u.float() - v.float())
                is_diff_one = (index_diff == 1)

                result_tensor = torch.zeros(graph.num_edges(), 2, dtype=torch.int)
                result_tensor[:, 1] = 1
                result_tensor[is_diff_one] = torch.tensor([1, 0], dtype=torch.int)
                graph.edata["edge_feat_0"] = result_tensor

                CG_data['mol_name'] = i.split("/")[-1]
                cg_model.append(CG_data)
                all_graph.append(graph)

            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")
            gc.collect()
        return cg_model, all_graph     

    # mapping
    def predict_center(self, model, x1, x2, x3, device = "cpu"):
        device = next(model.parameters()).device
        x1 = torch.tensor(x1, dtype=torch.float32).to(device)
        x2 = torch.tensor(x2, dtype=torch.float32).to(device)
        x3 = torch.tensor(x3, dtype=torch.float32).to(device)
        # build input: (b,9)
        X = torch.cat([x1, x2, x3], dim=1)
        with torch.no_grad():
            out = model(X)
        return out.cpu().numpy()  # (3,)
    
if __name__=="__main__":
    dataset = NucleotideDatasetPredictionCGFM("../martini2aa/test_origin/4X4P_B.pdb", cgmode = "c4p")
    #dataset = NucleotideDataset('/home/weihan/example/DL/non_ca_only2/')
    #dataset = NucleotideDataset('/home/weihan/example/DL/martini2aa/total_origin/')
    #torch.save(dataset, "martini_dataset_old2.pt")
    #print(len(dataset))
    
    #dataset = CachedNucleotideDataset_d("training_small_bb4.pt")
    #print(len(dataset))
    ''' 
    total_residue = []
    for i in range(len(dataset)):
        total_residue.append(dataset[i]['graph'].num_nodes())
    total_residue = np.array(total_residue)
    import matplotlib.pyplot as plt

    plt.hist(total_residue, bins=20, edgecolor='black')

    # 設定圖表的標題和軸標籤
    #plt.title('直方圖')
    plt.xlabel('number of residue')
    plt.ylabel('number of sample')
    #plt.xlim((0,500))

    # 顯示圖表
    plt.show()

    #print(dataset[0]['graph'].ndata['output_a'].size())
    

    total_conformation = []
    for i in dataset:
        total_conformation.append(i['graph'].ndata['output_s'][:,0:11])

    torsion_only = torch.concat(total_conformation, dim=0)   
    torsion_angle = (torch.rad2deg(torsion_only)).numpy()

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 6, figsize=(18, 10), subplot_kw={'projection': 'polar'})

    # 扁平化 axes 陣列，方便迴圈
    axes = axes.flatten()
    title_list = [r"$\alpha$", r"$\beta$", r"$\gamma$", r"$\delta$", r"$\epsilon$", r"$\zeta$", r"$\tau_0$", r"$\tau_1$", r"$\tau_2$", r"$\tau_3$", r"$\tau_4$"]
    # 繪製 11 種角度的分布圖
    for i in range(11):
        ax = axes[i]
        
        # 從資料中選取第 i 種類型的所有角度
        angles_data = torsion_angle[:, i]

        # 將角度從「度」轉換為「弧度」
        # 由於數據範圍是 [0, 360]，轉換為弧度後就是 [0, 2*pi]
        angles_rad = np.deg2rad(angles_data)

        # 繪製極座標直方圖
        # bins 參數決定了直方圖的「桶」數，你可以根據需要調整
        # 為了覆蓋 360 度，通常會使用 36 或 72 等能被 360 整除的數
        ax.hist(angles_rad, bins=36, edgecolor='k', alpha=0.7, density=True)
        
        # 設定標題和座標軸
        ax.set_title(f'{title_list[i]}', va='bottom', fontsize=14)
        ax.set_theta_zero_location('N') # 設定 0 度在上方
        ax.set_theta_direction(-1)      # 設定順時針增加
        
        # 設定角度軸的標籤為度數 (0 到 360 度)
        # 極座標的 x 軸會自動在 2*pi (360度) 處與 0 重疊
        ax.set_xticks(np.deg2rad(np.arange(0, 360, 45))) # 每 45 度一個標籤
        ax.set_xticklabels(['0°', '45°', '90°', '135°', '180°', '225°', '270°', '315°'])
        
        # 隱藏徑向軸的標籤，因為它不重要
        ax.set_yticklabels([])

    # 移除最後一個空的子圖
    axes[-1].axis('off')

    # 調整子圖間距
    plt.tight_layout()

    # 顯示圖表
    plt.show()
    plt.savefig("./torsin_data.png", bbox_inches = "tight", dpi=300)
    '''