from torch.utils.data import Dataset
import MDAnalysis as mda
import traceback
import torch
import os
import numpy as np
from .models import EmbeddingModule
from .build_rigid_structure import calculate_na_info
from .calculate_properties import (get_molecular_geometry_lists,
                                   calculate_neighbors_within_cutoff,
                                   get_first_three_indices_flat_list,
                                   calculate_bond_properties,
                                   calculate_angles_and_torsions2,
                                   calculate_triangle_properties,
                                   transform_points,
                                   calculate_4points_properties)
from .mapping import (
    martini_mapping,
    com_mapping,
    c4p_mapping,
    pc4pn_mapping,
    spn3_mapping,
    p_mapping,
    o3p_mapping,
    c3p_mapping,
    custom_mapping,
    cg_parser_format,
)
import gc
import multiprocessing as mp
from openmm.app import PDBFile
import random
import numpy as np
from collections import Counter

from pdbfixer import PDBFixer
from Bio.PDB import PDBParser
from openmm.unit import nanometers
from pathlib import Path
import json

# load nucleotide dataset (RNA and DNA)
class NucleotideDataset(Dataset):
    def __init__(self, 
                 path: str, 
                 mode: str, 
                 NA_type: str,
                 num_embed: int = 8, 
                 embed_dim: int = 10, 
                 embed_mode: str = "embed"):
        # setup seed for embedding (cpu)
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        
        # setup seed for embedding (cuda)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self.path = path
        self.mode = mode
        self.NA_type = NA_type
        self.NA_table = {"A":0, "C":1, "G":2, "U":3, "DA":4, "DC":5, "DG":6, "DT":7}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.CG_data, self.graph = self.dataset_parser()
        
    def __len__(self):
        return len(self.CG_data)

    def __getitem__(self, idx):
        return {
            "cg_data": self.CG_data[idx],
            "graph": self.graph[idx]
        }

    # Nucleotide mapping + input + output
    def dataset_parser(self):
        all_file_list = get_absolute_file_paths_listdir(self.path)
        all_graph = []
        cg_model = []
        
        # open file
        for i in all_file_list:
            print(i.split("/")[-1])
            try:
                # CG mapping
                if self.mode == "martini":
                    CG_data = martini_mapping(i, NA_type=self.NA_type)
                    CG_data_ = CG_data
                elif self.mode == "com":
                    CG_data = com_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "c3p":
                    CG_data = c3p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "c4p":
                    CG_data = c4p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "o3p":
                    CG_data = o3p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "p":
                    CG_data = p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "pc4pn":
                    CG_data = pc4pn_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "spn3":
                    CG_data = spn3_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)

                # total properties
                embed_vector_list = []
                bond_scale_list = []
                bond_vector_list = []
                angle_list_list = []
                torsion_list_list = []
                contact_list_list = []
                coord_key_list = []
                bb_pos_list = []
                bb4_feature_list = []
                #
                # by segids
                #resname_list = (list(set(CG_data['segids'])))
                resname_list = list(dict.fromkeys(CG_data['segids']))
                for seg in resname_list:
                    indices_seg = [i for i, x in enumerate(CG_data['segids']) if x == seg]
                    pos_segid = np.array([CG_data['coords'][i] for i in indices_seg])
                    resname_segid = [CG_data['resname'][i] for i in indices_seg]
                    resid_segid = [CG_data['resids'][i] for i in indices_seg]

                    #
                    # build input (get from CG model - BB1, BB2, BB3)
                    if self.mode in ['martini', 'pc4pn', 'spn3']:
                        bb_index = get_first_three_indices_flat_list(resid_segid)
                        resname_key = [self.NA_table[resname_segid[i]] for i in bb_index[::3]]
                    else:
                        bb_index = range(len(resid_segid))
                        resname_key = [self.NA_table[resname_segid[i]] for i in bb_index]
                        
                    resid_uniq = np.array(([int(i) for i in list(set(resid_segid))]))
                    resid_uniq_num = (np.max(resid_uniq) - np.min(resid_uniq)) + 1
                    #if resid_uniq_num != resid_uniq.shape[0]:
                    #    print("not continue")
                    #    continue
                    
                    bb_coord = [pos_segid[i] for i in bb_index]
                    coord_key = []
                    bb_triangle_list = []
                    bb_pos = []
                    bb4_feature = []

                    # for center of mass
                    uni_resid = sorted(list(set(resid_segid)))
                    for ci_ in uni_resid:
                        indices = [i for i, v in enumerate(resid_segid) if v == ci_]
                        coord_key.append(np.mean(pos_segid[indices], axis = 0))
                    #

                    # for martini
                    if self.mode == "martini":
                        for ck_ in range(int(len(bb_index)/3)):
                            #coord_key.append(np.mean(np.array(bb_coord[ck_*3:ck_*3+3]), axis = 0))
                            bb_pos.append(torch.tensor(transform_points(bb_coord[ck_*3:ck_*3+3])).reshape(9))
                        
                        #
                        # 4-bead feature 
                        CG_data_bb4 = martini_mapping(i, mode="directly")
                        indices_seg_bb4 = [i for i, x in enumerate(CG_data_bb4['segids']) if x == seg]
                        #
                        pos_segid_bb4 = [CG_data_bb4['coords'][i] for i in indices_seg_bb4]
                        resname_segid_bb4 = [CG_data_bb4['resname'][i] for i in indices_seg_bb4]
                        resid_segid_bb4 = [CG_data_bb4['resids'][i] for i in indices_seg_bb4]
                        bb_index_bb4 = get_first_three_indices_flat_list(resid_segid_bb4)
                        #
                        bb_coord_bb4 = [pos_segid_bb4[i] for i in bb_index_bb4]
                        bb4_feature = []
                        for ck_ in range(int(len(bb_index_bb4)/3)-1):
                            bb4_feature.append(calculate_4points_properties(bb_coord_bb4[ck_*3:ck_*3+4]))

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

                    ## residue embed (10)
                    embed_vector = self.embed_model(torch.tensor(resname_key))

                    # add into list
                    embed_vector_list.append(embed_vector)
                    bond_scale_list.append(bond_scale)
                    angle_list_list.append(angle_list_)
                    torsion_list_list.append(torsion_list_)
                    contact_list_list.append(contact_list)
                    bond_vector_list.append(bond_vector.view(-1, 4, 3))
                    bb4_feature_list += bb4_feature
                    bb_pos_list += bb_pos
                    coord_key_list += coord_key
                
                # concat
                embed_vector = torch.cat(embed_vector_list,dim=0)
                bond_scale = torch.cat(bond_scale_list,dim=0)
                angle_list_ = torch.cat(angle_list_list,dim=0)
                torsion_list_ = torch.cat(torsion_list_list,dim=0)
                contact_list = torch.cat(contact_list_list,dim=0)
                bond_vector = torch.cat(bond_vector_list,dim=0)
                coord_key = coord_key_list
                bb_pos = bb_pos_list
                bb4_feature = bb4_feature_list
    

                ## build graph 
                tensor_list = [torch.from_numpy(arr) for arr in coord_key]
                pos = torch.stack(tensor_list)
                graph = dgl.radius_graph(pos, 10)
                edge_src, edge_dst = graph.edges()
                graph.ndata['node_feat_0'] = (torch.cat([embed_vector, bond_scale, angle_list_, torsion_list_, contact_list], dim=1).float()).unsqueeze(2)
                graph.ndata['node_feat_1'] = bond_vector.float()
                graph.edata['rel_pos'] = pos[edge_dst] - pos[edge_src]
                if self.mode == "martini":
                    graph.ndata['bb_pos'] = torch.stack(bb_pos).float()
                    graph.ndata['bb4'] = torch.stack(bb4_feature).float()
                #
                if torch.isnan(graph.ndata['node_feat_0']).any() == True:
                    print("including nan (node feature)")
                    continue
                #
                u, v = graph.edges()
                index_diff = torch.abs(u.float() - v.float())
                is_diff_one = (index_diff == 1)
                #
                result_tensor = torch.zeros(graph.num_edges(), 2, dtype=torch.int)
                result_tensor[:, 1] = 1
                result_tensor[is_diff_one] = torch.tensor([1, 0], dtype=torch.int)
                graph.edata["edge_feat_0"] = result_tensor

                # build output (get from FA model)
                result = calculate_na_info(i)
                sample_label_s = []
                sample_label_a = []
                for j in result:
                    label_s = torch.tensor([j['alpha'], j['beta'],
                                            j['gamma'], j['delta'],
                                            j['epsilon'], j['zeta'],
                                            j['v0'], j['v1'],
                                            j['v2'], j['v3'],
                                            j['v4'],
                                            j['alpha_a'], j['beta_a'],
                                            j['gamma_a'], j['delta_a'],
                                            j['epsilon_a'], j['zeta_a'],
                                            j['alpha_b'], j['beta_b'],
                                            j['gamma_b'], j['delta_b'],
                                            j['epsilon_b'], j['zeta_b']])

                    sample_label_s.append(label_s)
                    sample_label_a.append(j['unit_pos'])

                graph.ndata['output_s'] = torch.stack(sample_label_s).float()
                graph.ndata['output_a'] = torch.stack(sample_label_a).float()

                CG_data['mol_name'] = i.split("/")[-1]
                CG_data['martini'] = CG_data_
                cg_model.append(CG_data)
                all_graph.append(graph)

            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")

            gc.collect()
            
        return cg_model, all_graph
#
# load nucleotide dataset (tensor)
class NucleotideDataset_tensor(Dataset):
    def __init__(self,
                 path: str,
                 mode: str,
                 NA_type: str,
                 num_embed: int = 8,
                 embed_dim: int = 10,
                 embed_mode: str = "embed",
                 custom_atom_name: str = None):
        # setup seed for embedding (cpu)
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        # setup seed for embedding (cuda)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self.path = path
        self.mode = mode
        self.NA_type = NA_type
        self.custom_atom_name = custom_atom_name
        self.NA_table = {"A":0, "C":1, "G":2, "U":3, "DA":4, "DC":5, "DG":6, "DT":7}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.node_scale, self.node_vector, self.bb_feature, self.output_a, self.martini_structure, self.mask_list, self.coords, self.coords_3p = self.dataset_parser()

    def __len__(self):
        return len(self.node_scale)

    def __getitem__(self, idx):
        if self.mode == "martini":
            return {
                "node_scale": self.node_scale[idx],
                "node_vector": self.node_vector[idx],
                "bb_feature": self.bb_feature[idx],
                "output_a": self.output_a[idx],
                "martini_structure": self.martini_structure[idx],
                "mask_list": self.mask_list[idx],
            }
        elif self.mode in ("pc4pn", "spn3"):
            return {
                "node_scale": self.node_scale[idx],
                "node_vector": self.node_vector[idx],
                "output_a": self.output_a[idx],
                "martini_structure": self.martini_structure[idx],
                "mask_list": self.mask_list[idx],
                "coords": self.coords[idx],
                "coords_3p": self.coords_3p[idx],
            }
        else:
            return {
                "node_scale": self.node_scale[idx],
                "node_vector": self.node_vector[idx],
                "output_a": self.output_a[idx],
                "martini_structure": self.martini_structure[idx],
                "mask_list": self.mask_list[idx],
                "coords": self.coords[idx],
            }

    # Nucleotide mapping + input + output
    def dataset_parser(self):
        all_file_list = get_absolute_file_paths_listdir(self.path)
        all_graph = []
        cg_model = []

        total_node_scale = []
        total_node_vector = []
        total_bb_feature = []
        total_output_a = []
        total_martini_structure = []
        total_mask_list = []
        total_dccm = []
        total_coords = []
        total_coords_3p = []

        # with open('pdb_filter.json', 'r', encoding='utf-8') as f:
        #     pdb_filter = json.load(f)
        if os.path.exists('before_rna.txt'):
            with open('before_rna.txt', 'r') as f:
                pdb_list = [f"{line.strip()}.pdb" for line in f if line.strip()]
        else:
            pdb_list = []

        # open file
        for i in all_file_list:
            if "molprobity" in i:
                continue
            print(i.split("/")[-1])
            # pdb_id = (Path(i).stem).split("_")[0].lower()
            # if pdb_filter[pdb_id]["experimental_method"] in ["X-RAY DIFFRACTION"]:
            #     if float(pdb_filter[pdb_id]["resolution"]) >= 3:
            #         print("no pass")
            #         continue
            # elif pdb_filter[pdb_id]["experimental_method"] in ["ELECTRON MICROSCOPY"]:
            #     if float(pdb_filter[pdb_id]["resolution"]) >= 3.5:
            #         print("no pass")
            #         continue
            # else:
            #     print("no pass")
            #     continue
            #
            if check_quality(i) != True:
                print("low quality")
                continue
            # if check_nucleic_backbone(i) != True:
            #     print("no continue")
            #     continue
            if (i.split("/")[-1]).split("_")[0]+".pdb" in pdb_list:
                continue
            #
            try:
                # CG mapping
                if self.mode == "martini":
                    CG_data = martini_mapping(i, NA_type=self.NA_type)
                    CG_data_ = CG_data
                elif self.mode == "com":
                    CG_data = com_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "c3p":
                    CG_data = c3p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "c4p":
                    CG_data = c4p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "o3p":
                    CG_data = o3p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "p":
                    CG_data = p_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "pc4pn":
                    CG_data = pc4pn_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "spn3":
                    CG_data = spn3_mapping(i,NA_type=self.NA_type)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)
                elif self.mode == "custom":
                    CG_data = custom_mapping(i, NA_type=self.NA_type, atom_name=self.custom_atom_name)
                    CG_data_ = martini_mapping(i, NA_type=self.NA_type)

                # total properties
                embed_vector_list = []
                bond_scale_list = []
                bond_vector_list = []
                angle_list_list = []
                torsion_list_list = []
                contact_list_list = []
                coord_key_list = []
                coord_key_3p_list = []
                bb_pos_list = []
                bb4_feature_list = []
                #
                # by segids
                #resname_list = (list(set(CG_data['segids'])))
                resname_list = list(dict.fromkeys(CG_data['segids']))
                for seg in resname_list:
                    indices_seg = [i for i, x in enumerate(CG_data['segids']) if x == seg]
                    pos_segid = np.array([CG_data['coords'][i] for i in indices_seg])
                    resname_segid = [CG_data['resname'][i] for i in indices_seg]
                    resid_segid = [CG_data['resids'][i] for i in indices_seg]

                    #
                    # build input (get from CG model - BB1, BB2, BB3)
                    if self.mode in ['martini', 'pc4pn', 'spn3']:
                        bb_index = get_first_three_indices_flat_list(resid_segid)
                        resname_key = [self.NA_table[resname_segid[i]] for i in bb_index[::3]]
                    else:
                        bb_index = range(len(resid_segid))
                        resname_key = [self.NA_table[resname_segid[i]] for i in bb_index]
                                            
                    bb_coord = [pos_segid[i] for i in bb_index]
                    coord_key = []
                    bb_triangle_list = []
                    bb_pos = []
                    bb4_feature = []
                    coord_key_3p = []

                    # for center of mass
                    uni_resid = list(dict.fromkeys(resid_segid))
                    for ci_ in uni_resid:
                        indices = [i for i, v in enumerate(resid_segid) if v == ci_]
                        coord_key.append(np.mean(pos_segid[indices], axis = 0))
                    #
                    if self.mode in ("pc4pn", "spn3"):
                        for ci_ in uni_resid:
                            indices = [i for i, v in enumerate(resid_segid) if v == ci_]
                            coord_key_3p.append(pos_segid[indices])

                    # for martini
                    if self.mode == "martini":
                        for ck_ in range(int(len(bb_index)/3)):
                            #coord_key.append(np.mean(np.array(bb_coord[ck_*3:ck_*3+3]), axis = 0))
                            bb_pos.append(torch.tensor(transform_points(bb_coord[ck_*3:ck_*3+3])).reshape(9))
                        
                        #
                        # 4-bead feature 
                        CG_data_bb4 = martini_mapping(i,NA_type=self.NA_type)
                        indices_seg_bb4 = [i for i, x in enumerate(CG_data_bb4['segids']) if x == seg]
                        #
                        pos_segid_bb4 = [CG_data_bb4['coords'][i] for i in indices_seg_bb4]
                        resname_segid_bb4 = [CG_data_bb4['resname'][i] for i in indices_seg_bb4]
                        resid_segid_bb4 = [CG_data_bb4['resids'][i] for i in indices_seg_bb4]
                        bb_index_bb4 = get_first_three_indices_flat_list(resid_segid_bb4)
                        #
                        bb_coord_bb4 = [pos_segid_bb4[i] for i in bb_index_bb4]
                        bb4_feature = []
                        #for ck_ in range(int(len(bb_index_bb4)/3)):
                        for ck_ in range(int(len(bb_index_bb4)/3)):
                            real_index = bb_index_bb4[ck_*3]
                            bb4_feature.append(calculate_4points_properties(pos_segid_bb4[real_index:real_index+4]))
                            #bb4_feature.append(calculate_4points_properties(bb_coord_bb4[(ck_+1)*3-1:(ck_+1)*3+3]))
                            #bb4_feature.append(calculate_triangle_properties(bb_coord_bb4[ck_*3:ck_*3+3]))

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

                    ## residue embed (10)
                    embed_vector = self.embed_model(torch.tensor(resname_key))

                    # add into list
                    embed_vector_list.append(embed_vector)
                    bond_scale_list.append(bond_scale)
                    angle_list_list.append(angle_list_)
                    torsion_list_list.append(torsion_list_)
                    contact_list_list.append(contact_list)
                    bond_vector_list.append(bond_vector.view(-1, 5, 3))
                    bb4_feature_list += bb4_feature
                    bb_pos_list += bb_pos
                    coord_key_list += coord_key
                    coord_key_3p_list += coord_key_3p
     
                # concat
                embed_vector = torch.cat(embed_vector_list,dim=0)
                bond_scale = torch.cat(bond_scale_list,dim=0)
                angle_list_ = torch.cat(angle_list_list,dim=0)
                torsion_list_ = torch.cat(torsion_list_list,dim=0)
                contact_list = torch.cat(contact_list_list,dim=0)
                bond_vector = torch.cat(bond_vector_list,dim=0)
                coord_key = coord_key_list
                coord_key_3p = coord_key_3p_list
                bb_pos = bb_pos_list
                bb4_feature = bb4_feature_list

                # skip sub res_id
                if torch.isnan(bond_scale).any() == True:
                    print("sub_id")
                    continue
    
                # build output (get from FA model)
                result = calculate_na_info(i)
                sample_label_s = []
                sample_label_a = []
                for j in result:
                    label_s = torch.tensor([j['alpha'], j['beta'],
                                            j['gamma'], j['delta'],
                                            j['epsilon'], j['zeta'],
                                            j['v0'], j['v1'],
                                            j['v2'], j['v3'],
                                            j['v4'],
                                            j['alpha_a'], j['beta_a'],
                                            j['gamma_a'], j['delta_a'],
                                            j['epsilon_a'], j['zeta_a'],
                                            j['alpha_b'], j['beta_b'],
                                            j['gamma_b'], j['delta_b'],
                                            j['epsilon_b'], j['zeta_b']])

                    sample_label_s.append(label_s)
                    sample_label_a.append(j['unit_pos_origin'])
                
                # skip sub res_id
                if len(result) != bond_scale.shape[0]:
                    print("sub_id")
                    continue
                #
                CG_data['mol_name'] = i.split("/")[-1]
                CG_data['martini'] = CG_data_
                #cg_model.append(CG_data)
                total_node_scale.append((torch.cat([embed_vector, bond_scale, angle_list_, torsion_list_], dim=1).float()))
                total_node_vector.append(bond_vector.float())
                if self.mode == "martini":
                    total_bb_feature.append(torch.stack(bb4_feature).float())
                total_output_a.append(torch.stack(sample_label_a).float())
                martini_structure, mask_list = cg_format_training([CG_data], mode = self.mode)
                if (martini_structure[:,:-1,:] == 0).all(dim=-1).any():
                    print("missing atoms")
                    continue

                mask_tensor = torch.zeros([martini_structure.shape[0],1])
                mask_tensor[mask_list] = 1
                total_martini_structure.append(martini_structure)
                total_mask_list.append(mask_tensor)

                if self.mode in ("pc4pn", "spn3"):
                    total_coords_3p.append(torch.from_numpy(np.array(coord_key_3p)))

                #
                total_coords.append(torch.from_numpy(np.array(coord_key)))

            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")

            gc.collect()

        if self.mode == "martini":
            #return torch.cat(total_node_scale, dim=0), torch.cat(total_node_vector, dim=0), torch.cat(total_bb_feature, dim=0), torch.cat(total_output_a, dim=0), torch.cat(total_martini_structure, dim=0), torch.cat(total_mask_list, dim=0)
            return total_node_scale, total_node_vector, total_bb_feature, total_output_a, total_martini_structure, total_mask_list, [], []
        else:
            #return torch.cat(total_node_scale, dim=0), torch.cat(total_node_vector, dim=0), torch.tensor([]), torch.cat(total_output_a, dim=0), torch.cat(total_martini_structure, dim=0), torch.cat(total_mask_list, dim=0)
            return total_node_scale, total_node_vector, [], total_output_a, total_martini_structure, total_mask_list, total_coords, total_coords_3p
#


# ---------------------------------------------------------------------------
# Worker (multiprocessing) version of NucleotideDataset_tensor.
#
# The parsing of every PDB file is completely independent, so it can be spread
# across worker processes. To keep the produced data order *identical* to the
# serial NucleotideDataset_tensor, results are gathered with Pool.imap (which
# preserves input order) over the file list in its original order, and skipped
# files simply return None and are dropped while keeping the surviving order.
# ---------------------------------------------------------------------------

# Per-worker global state, populated once per worker by _nds_worker_init.
_NDS_WORKER = {}


def _nds_worker_init(mode, NA_type, num_embed, embed_dim, embed_mode, pdb_list):
    """Pool initializer: rebuild the seeded embedding model inside each worker.

    The exact same seed (22) and construction order as NucleotideDataset_tensor
    is used, so the EmbeddingModule weights are bit-identical to the serial run.
    """
    seed = 22
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # avoid CPU thread oversubscription when many workers run in parallel
    torch.set_num_threads(1)

    _NDS_WORKER["mode"] = mode
    _NDS_WORKER["NA_type"] = NA_type
    _NDS_WORKER["NA_table"] = {"A": 0, "C": 1, "G": 2, "U": 3,
                               "DA": 4, "DC": 5, "DG": 6, "DT": 7}
    _NDS_WORKER["embed_model"] = EmbeddingModule(num_embed, embed_dim, embed_mode)
    _NDS_WORKER["pdb_list"] = pdb_list


def _nds_process_one_file(i):
    """Process a single PDB file.

    Returns a dict with the same tensors that NucleotideDataset_tensor appends
    to its total_* lists, or None if the file should be skipped (mirrors every
    `continue`/exception branch of the serial parser).
    """
    mode = _NDS_WORKER["mode"]
    NA_type = _NDS_WORKER["NA_type"]
    NA_table = _NDS_WORKER["NA_table"]
    embed_model = _NDS_WORKER["embed_model"]
    pdb_list = _NDS_WORKER["pdb_list"]

    if "molprobity" in i:
        return None
    print(i.split("/")[-1])

    if check_quality(i) != True:
        print("low quality")
        return None
    if (i.split("/")[-1]).split("_")[0] + ".pdb" in pdb_list:
        return None

    try:
        # CG mapping
        if mode == "martini":
            CG_data = martini_mapping(i, NA_type=NA_type)
            CG_data_ = CG_data
        elif mode == "com":
            CG_data = com_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)
        elif mode == "c3p":
            CG_data = c3p_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)
        elif mode == "c4p":
            CG_data = c4p_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)
        elif mode == "o3p":
            CG_data = o3p_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)
        elif mode == "p":
            CG_data = p_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)
        elif mode == "pc4pn":
            CG_data = pc4pn_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)
        elif mode == "spn3":
            CG_data = spn3_mapping(i, NA_type=NA_type)
            CG_data_ = martini_mapping(i, NA_type=NA_type)

        # total properties
        embed_vector_list = []
        bond_scale_list = []
        bond_vector_list = []
        angle_list_list = []
        torsion_list_list = []
        contact_list_list = []
        coord_key_list = []
        coord_key_3p_list = []
        bb_pos_list = []
        bb4_feature_list = []
        #
        # by segids
        resname_list = list(dict.fromkeys(CG_data['segids']))
        for seg in resname_list:
            indices_seg = [i for i, x in enumerate(CG_data['segids']) if x == seg]
            pos_segid = np.array([CG_data['coords'][i] for i in indices_seg])
            resname_segid = [CG_data['resname'][i] for i in indices_seg]
            resid_segid = [CG_data['resids'][i] for i in indices_seg]

            #
            # build input (get from CG model - BB1, BB2, BB3)
            if mode in ['martini', 'pc4pn', 'spn3']:
                bb_index = get_first_three_indices_flat_list(resid_segid)
                resname_key = [NA_table[resname_segid[i]] for i in bb_index[::3]]
            else:
                bb_index = range(len(resid_segid))
                resname_key = [NA_table[resname_segid[i]] for i in bb_index]

            bb_coord = [pos_segid[i] for i in bb_index]
            coord_key = []
            bb_triangle_list = []
            bb_pos = []
            bb4_feature = []
            coord_key_3p = []

            # for center of mass
            uni_resid = list(dict.fromkeys(resid_segid))
            for ci_ in uni_resid:
                indices = [i for i, v in enumerate(resid_segid) if v == ci_]
                coord_key.append(np.mean(pos_segid[indices], axis=0))
            #
            if mode in ("pc4pn", "spn3"):
                for ci_ in uni_resid:
                    indices = [i for i, v in enumerate(resid_segid) if v == ci_]
                    coord_key_3p.append(pos_segid[indices])

            # for martini
            if mode == "martini":
                for ck_ in range(int(len(bb_index) / 3)):
                    bb_pos.append(torch.tensor(transform_points(bb_coord[ck_ * 3:ck_ * 3 + 3])).reshape(9))

                #
                # 4-bead feature
                CG_data_bb4 = martini_mapping(i, NA_type=NA_type)
                indices_seg_bb4 = [i for i, x in enumerate(CG_data_bb4['segids']) if x == seg]
                #
                pos_segid_bb4 = [CG_data_bb4['coords'][i] for i in indices_seg_bb4]
                resname_segid_bb4 = [CG_data_bb4['resname'][i] for i in indices_seg_bb4]
                resid_segid_bb4 = [CG_data_bb4['resids'][i] for i in indices_seg_bb4]
                bb_index_bb4 = get_first_three_indices_flat_list(resid_segid_bb4)
                #
                bb_coord_bb4 = [pos_segid_bb4[i] for i in bb_index_bb4]
                bb4_feature = []
                for ck_ in range(int(len(bb_index_bb4) / 3)):
                    real_index = bb_index_bb4[ck_ * 3]
                    bb4_feature.append(calculate_4points_properties(pos_segid_bb4[real_index:real_index + 4]))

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
            _, contact_list = calculate_neighbors_within_cutoff(coord_key, 10)
            contact_list = contact_list.unsqueeze(1)

            ## bond scale and vector - scale (4), vector (12)
            bond_scale, bond_vector = calculate_bond_properties(coord_key)

            ## residue embed (10)
            embed_vector = embed_model(torch.tensor(resname_key))

            # add into list
            embed_vector_list.append(embed_vector)
            bond_scale_list.append(bond_scale)
            angle_list_list.append(angle_list_)
            torsion_list_list.append(torsion_list_)
            contact_list_list.append(contact_list)
            bond_vector_list.append(bond_vector.view(-1, 5, 3))
            bb4_feature_list += bb4_feature
            bb_pos_list += bb_pos
            coord_key_list += coord_key
            coord_key_3p_list += coord_key_3p

        # concat
        embed_vector = torch.cat(embed_vector_list, dim=0)
        bond_scale = torch.cat(bond_scale_list, dim=0)
        angle_list_ = torch.cat(angle_list_list, dim=0)
        torsion_list_ = torch.cat(torsion_list_list, dim=0)
        contact_list = torch.cat(contact_list_list, dim=0)
        bond_vector = torch.cat(bond_vector_list, dim=0)
        coord_key = coord_key_list
        coord_key_3p = coord_key_3p_list
        bb_pos = bb_pos_list
        bb4_feature = bb4_feature_list

        # skip sub res_id
        if torch.isnan(bond_scale).any() == True:
            print("sub_id")
            return None

        # build output (get from FA model)
        result = calculate_na_info(i)
        sample_label_s = []
        sample_label_a = []
        for j in result:
            label_s = torch.tensor([j['alpha'], j['beta'],
                                    j['gamma'], j['delta'],
                                    j['epsilon'], j['zeta'],
                                    j['v0'], j['v1'],
                                    j['v2'], j['v3'],
                                    j['v4'],
                                    j['alpha_a'], j['beta_a'],
                                    j['gamma_a'], j['delta_a'],
                                    j['epsilon_a'], j['zeta_a'],
                                    j['alpha_b'], j['beta_b'],
                                    j['gamma_b'], j['delta_b'],
                                    j['epsilon_b'], j['zeta_b']])

            sample_label_s.append(label_s)
            sample_label_a.append(j['unit_pos_origin'])

        # skip sub res_id
        if len(result) != bond_scale.shape[0]:
            print("sub_id")
            return None
        #
        CG_data['mol_name'] = i.split("/")[-1]
        CG_data['martini'] = CG_data_

        out = {}
        out["node_scale"] = torch.cat([embed_vector, bond_scale, angle_list_, torsion_list_], dim=1).float()
        out["node_vector"] = bond_vector.float()
        out["bb_feature"] = torch.stack(bb4_feature).float() if mode == "martini" else None
        out["output_a"] = torch.stack(sample_label_a).float()

        martini_structure, mask_list = cg_format_training([CG_data], mode=mode)
        if (martini_structure[:, :-1, :] == 0).all(dim=-1).any():
            print("missing atoms")
            return None

        mask_tensor = torch.zeros([martini_structure.shape[0], 1])
        mask_tensor[mask_list] = 1
        out["martini_structure"] = martini_structure
        out["mask_tensor"] = mask_tensor

        out["coords_3p"] = torch.from_numpy(np.array(coord_key_3p)) if mode in ("pc4pn", "spn3") else None
        out["coords"] = torch.from_numpy(np.array(coord_key))

        return out

    except:
        print(traceback.format_exc())
        print(i.split("/")[-1] + " failed")
        return None
    finally:
        gc.collect()


class NucleotideDataset_tensor_worker(Dataset):
    """Multiprocessing (worker) version of NucleotideDataset_tensor.

    Produces exactly the same data in exactly the same order as
    NucleotideDataset_tensor, but parses the PDB files in parallel across
    `num_workers` processes.
    """

    def __init__(self,
                 path: str,
                 mode: str,
                 NA_type: str,
                 num_embed: int = 8,
                 embed_dim: int = 10,
                 embed_mode: str = "embed",
                 num_workers: int = None):
        # setup seed for embedding (cpu) -- matches NucleotideDataset_tensor
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        # setup seed for embedding (cuda)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        self.path = path
        self.mode = mode
        self.NA_type = NA_type
        self.num_embed = num_embed
        self.embed_dim = embed_dim
        self.embed_mode = embed_mode
        self.num_workers = num_workers if num_workers is not None else (os.cpu_count() or 1)
        self.NA_table = {"A": 0, "C": 1, "G": 2, "U": 3, "DA": 4, "DC": 5, "DG": 6, "DT": 7}
        # keep a local embed_model for API parity with NucleotideDataset_tensor
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        (self.node_scale, self.node_vector, self.bb_feature, self.output_a,
         self.martini_structure, self.mask_list, self.coords, self.coords_3p) = self.dataset_parser()

    def __len__(self):
        return len(self.node_scale)

    def __getitem__(self, idx):
        if self.mode == "martini":
            return {
                "node_scale": self.node_scale[idx],
                "node_vector": self.node_vector[idx],
                "bb_feature": self.bb_feature[idx],
                "output_a": self.output_a[idx],
                "martini_structure": self.martini_structure[idx],
                "mask_list": self.mask_list[idx],
            }
        elif self.mode in ("pc4pn", "spn3"):
            return {
                "node_scale": self.node_scale[idx],
                "node_vector": self.node_vector[idx],
                "output_a": self.output_a[idx],
                "martini_structure": self.martini_structure[idx],
                "mask_list": self.mask_list[idx],
                "coords": self.coords[idx],
                "coords_3p": self.coords_3p[idx],
            }
        else:
            return {
                "node_scale": self.node_scale[idx],
                "node_vector": self.node_vector[idx],
                "output_a": self.output_a[idx],
                "martini_structure": self.martini_structure[idx],
                "mask_list": self.mask_list[idx],
                "coords": self.coords[idx],
            }

    # Nucleotide mapping + input + output (parallel over files, order preserved)
    def dataset_parser(self):
        all_file_list = get_absolute_file_paths_listdir(self.path)

        total_node_scale = []
        total_node_vector = []
        total_bb_feature = []
        total_output_a = []
        total_martini_structure = []
        total_mask_list = []
        total_coords = []
        total_coords_3p = []

        with open('before_rna.txt', 'r') as f:
            pdb_list = [f"{line.strip()}.pdb" for line in f if line.strip()]

        initargs = (self.mode, self.NA_type, self.num_embed,
                    self.embed_dim, self.embed_mode, pdb_list)

        # imap preserves the order of all_file_list, so the surviving (non-None)
        # results appear in exactly the same order as the serial parser.
        with mp.Pool(processes=self.num_workers,
                     initializer=_nds_worker_init,
                     initargs=initargs) as pool:
            for out in pool.imap(_nds_process_one_file, all_file_list):
                if out is None:
                    continue
                total_node_scale.append(out["node_scale"])
                total_node_vector.append(out["node_vector"])
                if self.mode == "martini":
                    total_bb_feature.append(out["bb_feature"])
                total_output_a.append(out["output_a"])
                total_martini_structure.append(out["martini_structure"])
                total_mask_list.append(out["mask_tensor"])
                if self.mode in ("pc4pn", "spn3"):
                    total_coords_3p.append(out["coords_3p"])
                total_coords.append(out["coords"])

        if self.mode == "martini":
            return total_node_scale, total_node_vector, total_bb_feature, total_output_a, total_martini_structure, total_mask_list, [], []
        else:
            return total_node_scale, total_node_vector, [], total_output_a, total_martini_structure, total_mask_list, total_coords, total_coords_3p
#
class NucleotideDataset_confidence(Dataset):
    def __init__(self, 
                cg_pos : list, 
                martini_pos: list,
                label: list,
                lddt: list):
        self.cg_pos = cg_pos
        self.martini_pos = martini_pos
        self.label = label
        self.lddt = lddt

    def __len__(self):
        return len(self.cg_pos)

    def __getitem__(self, idx):
        return {
            "cg_pos": self.cg_pos[idx],
            "martini_pos": self.martini_pos[idx],
            "pae": self.label[idx],
            "lddt": self.lddt[idx]
        }

# load cache dataset
class CachedNucleotideDataset(Dataset):
    def __init__(self, cache_file):
        data = torch.load(cache_file)  # data is List[Dict[str, Any]]

        print(len(data))
        # 
        self.CG_data = ([d["cg_data"] for d in data])
        self.graph = ([d["graph"] for d in data])

        # 防呆檢查
        assert len(self.CG_data) == len(self.graph), \
            "Data length mismatch"

    def __len__(self):
        return len(self.CG_data)
        #return len(self.bb4_x)

    def __getitem__(self, idx):
        return {
            "cg_data": self.CG_data[idx],
            "graph": self.graph[idx],
        }
#
# load cache dataset
class CachedNucleotideDataset_tensor(Dataset):
    def __init__(self, cache_file, mode = "martini"):
        data = torch.load(cache_file, weights_only=False)  # data is List[Dict[str, Any]]
        self.mode = mode
        # 
        self.node_scale = ([d["node_scale"] for d in data])
        self.node_vector = ([d["node_vector"] for d in data])
        if mode == "martini":
            self.bb_feature = ([d["bb_feature"] for d in data])
        self.output_a = ([d["output_a"] for d in data])
        self.martini_structure = ([d["martini_structure"] for d in data])
        self.mask_list = ([d["mask_list"] for d in data])
        if mode != "martini":
            self.coords_list = ([d["coords"] for d in data])
        if mode in ("pc4pn", "spn3"):
            self.coords_3p = ([d["coords_3p"] for d in data])

        # 防呆檢查
        #assert len(self.CG_data) == len(self.graph), \
        #    "Data length mismatch"

    def __len__(self):
        return len(self.node_scale)

    def __getitem__(self, idx):
        if self.mode == "martini":
            return {
                "node_scale": self.node_scale[idx].detach(),
                "node_vector": self.node_vector[idx].detach(),
                "bb_feature": self.bb_feature[idx].detach(),
                "output_a": self.output_a[idx].detach(),
                "martini_structure": self.martini_structure[idx].detach(),
                "mask_list": self.mask_list[idx].detach()
            }
        elif self.mode in ("pc4pn", "spn3"):
            return {
                "node_scale": self.node_scale[idx].detach(),
                "node_vector": self.node_vector[idx].detach(),
                "output_a": self.output_a[idx].detach(),
                "martini_structure": self.martini_structure[idx].detach(),
                "mask_list": self.mask_list[idx].detach(),
                "coords":self.coords_list[idx].detach(),
                "coords_3p": self.coords_3p[idx].detach(),
            }
        else:
            return {
                "node_scale": self.node_scale[idx].detach(),
                "node_vector": self.node_vector[idx].detach(),
                "output_a": self.output_a[idx].detach(),
                "martini_structure": self.martini_structure[idx].detach(),
                "mask_list": self.mask_list[idx].detach(),
                "coords":self.coords_list[idx].detach()
            }
#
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
#
def cg_format_training(cg_object, mode = None):
    coord_tensor = []
    mask_list = []
    total_resid = 0
    for j in range(len(cg_object)):
        #resname_list = (list(set(cg_object[j]["martini"]["segids"])))
        resname_list = list(dict.fromkeys(cg_object[j]["martini"]["segids"]))
        for seg in resname_list:
            martini_indices_seg = [i for i, x in enumerate(cg_object[j]["martini"]['segids']) if x == seg]
            martini_resid_seg = [cg_object[j]["martini"]["resids"][i] for i in martini_indices_seg]
            martini_coord_seg = np.array([cg_object[j]["martini"]["coords"][i] for i in martini_indices_seg])
            indices_seg = [i for i, x in enumerate(cg_object[j]['segids']) if x == seg]
            coord_seg = np.array([cg_object[j]["coords"][i] for i in indices_seg])
            #
            # Group beads by residue. Prefer MDAnalysis resindices (always unique
            # per physical residue) when available; otherwise fall back to
            # consecutive resid grouping. Counter(resid) is wrong for MD-frame
            # PDBs where duplicate resids can appear within the same segment.
            martini_data = cg_object[j]["martini"]
            if "resindices" in martini_data:
                _group_ids = [martini_data["resindices"][i] for i in martini_indices_seg]
            else:
                _group_ids = martini_resid_seg
            keys = []
            counts = []
            _cur_id = object()  # sentinel that never equals a real id
            for _gid in _group_ids:
                if _gid != _cur_id:
                    keys.append(_gid)
                    counts.append(1)
                    _cur_id = _gid
                else:
                    counts[-1] += 1
            #
            start = 0
            for i in range(len(counts)):
                coord_sel = torch.from_numpy(martini_coord_seg[start:start + counts[i], :])
                if mode in ("pc4pn", "spn3"):
                    coord_sel_pos = torch.from_numpy(coord_seg[i*3:i*3+3, :])
                    #center = coord_sel.mean(dim=0)
                    points_translated = coord_sel - coord_sel_pos.mean(dim=0)
                elif mode  == "martini":
                    #coord_sel_pos = torch.from_numpy(coord_seg[i, :])
                    points_translated = coord_sel
                else:
                    coord_sel_pos = torch.from_numpy(coord_seg[i, :])
                    points_translated = coord_sel - coord_sel_pos

                # Pad to exactly 7 beads; pyrimidines have 6, purines have 7
                n_beads = points_translated.shape[0]
                if n_beads < 7:
                    mask_list.append(i + total_resid)
                    padding = torch.zeros(7 - n_beads, 3)
                    points_translated = torch.cat([points_translated, padding], dim=0)
                coord_tensor.append(points_translated)

                start += counts[i]
            total_resid += len(keys)

    
    return torch.stack(coord_tensor, dim=0), mask_list
#
def cg_format_prediction(cg_object):
    coord_tensor = []
    mask_list = []
    center_pos = []
    segids_list = []
    total_resid = 0
    total_resname = []
    resname_list = list(dict.fromkeys(cg_object["segids"]))
    for seg in resname_list:
        indices_seg = [i for i, x in enumerate(cg_object['segids']) if x == seg]
        resid_seg = [cg_object["resids"][i] for i in indices_seg]
        coord_seg = np.array([cg_object["coords"][i] for i in indices_seg])
        resname_seg = [cg_object["resname"][i] for i in indices_seg]
        segname_seg = [cg_object["segids"][i] for i in indices_seg]

        # Use resindices (unique per physical residue) when available so that
        # duplicate resids in MD-frame PDBs don't collapse two residues into one.
        _ri = cg_object.get("resindices")
        _group_seg = [_ri[i] for i in indices_seg] if _ri is not None else resid_seg
        keys = []
        counts = []
        _cur = object()
        for _g in _group_seg:
            if _g != _cur:
                keys.append(_g)
                counts.append(1)
                _cur = _g
            else:
                counts[-1] += 1
        start = 0
        for i in range(len(counts)):
            coord_sel = torch.from_numpy(coord_seg[start:start + counts[i], :])
            total_resname.append(resname_seg[start])
            # shift
            center = coord_sel.mean(dim=0)      # shape = (3,)
            points_translated = center.unsqueeze(0)
            center_pos.append(center.unsqueeze(0))
            # check size == 7
            if resname_seg[start] in ["C", "U", "DT", "DC"]:
                mask_list.append(i + total_resid)
            coord_tensor.append(points_translated)
            segids_list.append(segname_seg[start])

            start += counts[i]
        total_resid += len(keys)

    return torch.stack(coord_tensor, dim=0), mask_list, center_pos, total_resname, segids_list
#
def is_continuous(pdb_path: str) -> bool:
    """回傳 True 表示所有 chain 均連續，否則 False"""
    u = mda.Universe(pdb_path)
    for chain_id in set(u.atoms.chainIDs):
        resids = u.select_atoms(f"chainID {chain_id}").residues.resids
        if np.any(np.diff(resids) > 1):
            return False
    return True

def check_quality(filename_):
    fixer = PDBFixer(filename=filename_)

    # --- 檢查項目 A：檢查物理性缺失 (完全沒出現在 ATOM 行) ---
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    
    missing_atom = False
    # 檢查完全缺失的重原子
    if fixer.missingAtoms:
        for residue, atoms in fixer.missingAtoms.items():
            # 過濾掉 O2'
            atom_names = [a.name for a in atoms if a.name != "O2'"]
            if atom_names:
                missing_atom = True
                #print(f"[缺失] 殘基 {residue.name}{residue.id} 物理性缺失原子: {atom_names}")

    # --- 檢查項目 B：檢查座標異常 (在 ATOM 行但座標為 0,0,0) ---
    topology = fixer.topology
    positions = fixer.positions

    zero_coords_found = False
    for atom, pos in zip(topology.atoms(), positions):
        # 取得座標數值
        x, y, z = pos[0].value_in_unit(nanometers), pos[1].value_in_unit(nanometers), pos[2].value_in_unit(nanometers)
        
        # 檢查是否為 (0,0,0) 且不是 O2'
        if x == 0.0 and y == 0.0 and z == 0.0:
            if atom.name != "O2'":
                #print(f"[異常] 殘基 {atom.residue.name}{atom.residue.id} 原子 {atom.name} 座標為 (0,0,0)")
                zero_coords_found = True

    if not missing_atom and not zero_coords_found:
        # print("恭喜！未發現異常缺失或 0 座標重原子。")
        return True
    else:
        return False

def check_nucleic_backbone(pdb_path: str) -> bool:
    """
    驗證核酸骨幹 P-O5'-C5'-C4'-C3'-O3' 相鄰原子距離是否都不超過 3 Å。
    
    Parameters:
        pdb_path: PDB 檔案路徑
    
    Returns:
        True  — 所有 chain 的骨幹距離均 <= 3 Å
        False — 任一距離超過 3 Å
    """
    BACKBONE_ORDER = ["P", "O5'", "C5'", "C4'", "C3'", "O3'"]
    
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("structure", pdb_path)
    
    for model in structure:
        for chain in model:
            residues = [r for r in chain if r.id[0] == " "]
            
            for i, residue in enumerate(residues):
                atoms = {atom.name: atom for atom in residue}
                
                # 殘基內：P -> O5' -> C5' -> C4' -> C3' -> O3'
                for j in range(len(BACKBONE_ORDER) - 1):
                    a1_name = BACKBONE_ORDER[j]
                    a2_name = BACKBONE_ORDER[j + 1]
                    
                    if a1_name in atoms and a2_name in atoms:
                        if atoms[a1_name] - atoms[a2_name] > 3.0:
                            return False
                    else:
                        return False
                
                # 跨殘基：當前 O3' -> 下一殘基的 P
                if i + 1 < len(residues):
                    next_atoms = {atom.name: atom for atom in residues[i + 1]}
                    if "O3'" in atoms and "P" in next_atoms:
                        if atoms["O3'"] - next_atoms["P"] > 3.0:
                            return False  
                    else:
                        return False
                    
                if "P" in atoms:
                    if "O1P" in atoms and "O2P" in atoms:
                        for o_name in ["O1P", "O2P"]:
                            if atoms["P"] - atoms[o_name] > 3.0:
                                return False
                    elif "OP1" in atoms and "OP2" in atoms:
                        for o_name in ["OP1", "OP2"]:
                            if atoms["P"] - atoms[o_name] > 3.0:
                                return False
                    else:
                        # 兩組都不完整則視為無效
                        return False
                else:
                    return False
                #
    
    return True

def fix_pdb(pdb_path: str, output_path: str):
    fixer = PDBFixer(filename=pdb_path)
    
    # 找出缺失的殘基和原子
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    
    # 加回缺失的重原子
    fixer.addMissingAtoms()
    
    # 加回氫原子（可選）
    fixer.addMissingHydrogens(pH=7.0)
    
    # 輸出修復後的 PDB
    with open(output_path, "w") as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f)

# load nucleotide predict dataset (martini2aa - file mode)
class NucleotideDatasetPredictionCG_file(Dataset):
    def __init__(self, path, num_embed:int = 8, embed_dim:int = 10, embed_mode:str = "embed"):
        # setup seed for embedding (cpu)
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        
        # setup seed for embedding (cuda)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        self.path = path
        self.NA_table = {"A":0, "C":1, "G":2, "U":3, "DA":4, "DC":5, "DG":6, "DT":7}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.CG_data, self.graph, self.mask_list, self.seq_embed, self.res_list = self.dataset_parser()
    def __len__(self):
        return len(self.CG_data)
        #return self.bb4x.shape[0]

    def __getitem__(self, idx):
        return {
            "cg_data": self.CG_data[idx],
            "graph": self.graph[idx],
            "mask": self.mask_list[idx],
            "embed": self.seq_embed[idx],
            "res_list": self.res_list[idx]
        }

    # Nucleotide mapping + input + output
    def dataset_parser(self):
        all_file_list = [self.path]
        mask_list = {
            "A": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0]
                ]
            ),
            "DA": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0]
                ]
            ),
            "G": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1]
                ]
            ),
            "DG": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1]
                ]
            ),
            "C": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
            "DC": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
            "U": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
            "DT": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
        }
        sc_atom_list = {
            "U": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
            "DT": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C5M", "C6"],
            "DC": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
            "DG": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
            "DA": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
            "C": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
            "G": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
            "A": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"]
        }

        mask_ = []
        res_ = []
        for i in all_file_list:
            print(i.split("/")[-1])
            try:
                # CG mapping
                CG_data_bb4 = cg_parser_format(i)
                CG_data_bb4['mol_name'] = i.split("/")[-1]
                CG_data_bb4["martini"] = CG_data_bb4
                #
                # build input (get from CG model - BB1, BB2, BB3)
                # Use resindices (unique per physical residue) so that duplicate
                # resids in MD-frame PDBs don't collapse two residues into one.
                _group_key = CG_data_bb4.get('resindices', CG_data_bb4['resids'])
                bb_index = get_first_three_indices_flat_list(_group_key)
                resname_key = [self.NA_table[CG_data_bb4['resname'][i]] for i in bb_index[::3]]
                resname_list = [CG_data_bb4['resname'][i] for i in bb_index[::3]]
                embed_vector = self.embed_model(torch.tensor(resname_key))
                #
                # mask
                for res in resname_list:
                    mask_.append(mask_list[res])
                    res_.append(sc_atom_list[res])
                #
                # 4-bead feature
                bb_index_bb4 = get_first_three_indices_flat_list(_group_key)
                bb_coord_bb4 = [CG_data_bb4['coords'][i] for i in bb_index_bb4]
                bb4_feature = []
                for ck_ in range(int(len(bb_index_bb4)/3)):
                    real_index = bb_index_bb4[ck_*3]
                    bb4_feature.append(calculate_4points_properties(CG_data_bb4['coords'][real_index:real_index+4]))


            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")

        return [CG_data_bb4], [torch.stack(bb4_feature).float()], [torch.stack(mask_).float()], [embed_vector], [res_]

# load nucleotide predict dataset (martini2aa - aug mode)
class NucleotideDatasetPredictionCG_aug(Dataset):
    def __init__(self, path, num_embed:int = 8, embed_dim:int = 10, embed_mode:str = "embed"):
        # setup seed for embedding (cpu)
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        
        # setup seed for embedding (cuda)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        self.path = path
        
        self.NA_table = {"A":0, "C":1, "G":2, "U":3, "DA":4, "DC":5, "DG":6, "DT":7}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.CG_data, self.graph, self.mask_list, self.seq_embed, self.res_list = self.dataset_parser(path)
    def __len__(self):
        return len(self.CG_data)
        #return self.bb4x.shape[0]

    def __getitem__(self, idx):
        return {
            "cg_data": self.CG_data[idx],
            "graph": self.graph[idx],
            "mask": self.mask_list[idx],
            "embed": self.seq_embed[idx],
            "res_list": self.res_list[idx]
        }

    # Nucleotide mapping + input + output
    def dataset_parser(self, path):
        mask_list = {
            "A": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0]
                ]
            ),
            "DA": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0]
                ]
            ),
            "G": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1]
                ]
            ),
            "DG": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1]
                ]
            ),
            "C": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
            "DC": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
            "U": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
            "DT": torch.tensor(
                [
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [1,1,1],
                    [0,0,0],
                    [0,0,0]
                ]
            ),
        }
        sc_atom_list = {
            "U": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
            "DT": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C5M", "C6"],
            "DC": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
            "DG": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
            "DA": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
            "C": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
            "G": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
            "A": ["P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"]
        }

        mask_ = []
        res_ = []
        coord_list = path["coords"]
        for j in range(len(coord_list)):
            try:
                # CG mapping
                CG_data_bb4 = path
                CG_data_bb4["coords"] = coord_list[j]
                CG_data_bb4["martini"] = CG_data_bb4
                #
                # build input (get from CG model - BB1, BB2, BB3)
                _group_key = CG_data_bb4.get('resindices', CG_data_bb4['resids'])
                bb_index = get_first_three_indices_flat_list(_group_key)
                resname_key = [self.NA_table[CG_data_bb4['resname'][i]] for i in bb_index[::3]]
                resname_list = [CG_data_bb4['resname'][i] for i in bb_index[::3]]
                embed_vector = self.embed_model(torch.tensor(resname_key))
                #
                # mask
                for res in resname_list:
                    mask_.append(mask_list[res])
                    res_.append(sc_atom_list[res])
                #
                # 4-bead feature
                bb_index_bb4 = get_first_three_indices_flat_list(_group_key)
                bb_coord_bb4 = [CG_data_bb4['coords'][i] for i in bb_index_bb4]
                bb4_feature = []
                for ck_ in range(int(len(bb_index_bb4)/3)):
                    real_index = bb_index_bb4[ck_*3]
                    bb4_feature.append(calculate_4points_properties(CG_data_bb4['coords'][real_index:real_index+4]))


            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")

        return [CG_data_bb4], [torch.stack(bb4_feature).float()], [torch.stack(mask_).float()], [embed_vector], [res_]

# load nucleotide predict dataset (for all cases)
class NucleotideDatasetPredictionCGFM(Dataset):
    def __init__(self, 
                 path: str, 
                 mode: str, 
                 NA_type: str,
                 num_embed: int = 8, 
                 embed_dim: int = 10, 
                 embed_mode: str = "embed"):
        # setup seed for embedding (cpu)
        seed = 22
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        
        # setup seed for embedding (cuda)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        self.path = path
        self.mode = mode
        self.NA_type = NA_type
        self.NA_table = {"A":0, "C":1, "G":2, "U":3, "DA":4, "DC":5, "DG":6, "DT":7}
        self.embed_model = EmbeddingModule(num_embed, embed_dim, embed_mode)
        self.node_scale, self.node_vector, self.mask_list, self.total_martini_structure, self.ref_pos, self.ref_res, self.ref_seg, self.ref_pos_3p = self.dataset_parser()

    def __len__(self):
        return len(self.node_scale)

    def __getitem__(self):
        return {
            "node_scale": self.node_scale,
            "node_vector": self.node_vector,
            "mask_list": self.mask_list,
            "martini_structure": self.total_martini_structure,
            "ref_pos": self.ref_pos,
            "ref_pos_3p": self.ref_pos_3p,
            "ref_res": self.ref_res,
            "ref_seg": self.ref_seg
        }

    # Nucleotide mapping + input + output
    def dataset_parser(self):
        #all_file_list = get_absolute_file_paths_listdir(self.path)

        total_node_scale = []
        total_node_vector = []
        total_mask_list = []
        total_martini_structure = []

        # open file
        for i in [self.path]:
            print(i.split("/")[-1])
            try:
                
                if self.mode == "com":
                    CG_data = com_mapping(i,NA_type=self.NA_type, mode="prediction")
                elif self.mode == "c3p":
                    CG_data = c3p_mapping(i,NA_type=self.NA_type, mode="prediction")
                elif self.mode == "c4p":
                    CG_data = c4p_mapping(i,NA_type=self.NA_type, mode="prediction")
                elif self.mode == "o3p":
                    CG_data = o3p_mapping(i,NA_type=self.NA_type, mode="prediction")
                elif self.mode == "p":
                    CG_data = p_mapping(i,NA_type=self.NA_type, mode="prediction")
                elif self.mode == "pc4pn":
                    CG_data = pc4pn_mapping(i,NA_type=self.NA_type, mode="prediction")
                elif self.mode == "spn3":
                    CG_data = spn3_mapping(i,NA_type=self.NA_type, mode="prediction")

                # total properties
                embed_vector_list = []
                bond_scale_list = []
                bond_vector_list = []
                angle_list_list = []
                torsion_list_list = []
                contact_list_list = []
                coord_key_list = []
                coord_key_list_3p = []
                #
                # by segids
                #resname_list = (list(set(CG_data['segids'])))
                resname_list = list(dict.fromkeys(CG_data['segids']))
                for seg in resname_list:
                    indices_seg = [i for i, x in enumerate(CG_data['segids']) if x == seg]
                    pos_segid = np.array([CG_data['coords'][i] for i in indices_seg])
                    resname_segid = [CG_data['resname'][i] for i in indices_seg]
                    resid_segid = [CG_data['resids'][i] for i in indices_seg]
                    # Use resindices (unique per physical residue) when available so
                    # duplicate resids in MD-frame PDBs are handled correctly.
                    _ri = CG_data.get('resindices')
                    _group_seg = [_ri[i] for i in indices_seg] if _ri is not None else resid_segid

                    # unique group ids preserving insertion order (needed by both branches below)
                    uni_group = list(dict.fromkeys(_group_seg))

                    #
                    # build input (get from CG model - BB1, BB2, BB3)
                    if self.mode in ['martini', 'pc4pn', 'spn3']:
                        bb_index = get_first_three_indices_flat_list(_group_seg)
                        resname_key = [self.NA_table[resname_segid[i]] for i in bb_index[::3]]
                    else:
                        # com/p/c4p/c3p: 1 bead per residue — get_first_three_indices_flat_list
                        # requires ≥3 beads per group and returns nothing for single-bead groups.
                        # Use first occurrence per group instead.
                        _first_occ = {}
                        for _idx, _g in enumerate(_group_seg):
                            if _g not in _first_occ:
                                _first_occ[_g] = _idx
                        resname_key = [self.NA_table[resname_segid[_first_occ[g]]] for g in uni_group]

                    # corresponding resids for PDB output (may still be non-unique)
                    _group_to_resid = {}
                    for _g, _r in zip(_group_seg, resid_segid):
                        if _g not in _group_to_resid:
                            _group_to_resid[_g] = _r
                    uni_resid = [_group_to_resid[g] for g in uni_group]
                    resid_uniq = np.array(([int(i) for i in uni_resid]))
                    coord_key = []
                    coord_key_3p = []

                    # for center of mass — group by resindex, not resid
                    for gi_ in uni_group:
                        indices = [i for i, v in enumerate(_group_seg) if v == gi_]
                        coord_key.append(np.mean(pos_segid[indices], axis = 0))
                    #
                    if self.mode in ("pc4pn", "spn3"):
                        for gi_ in uni_group:
                            indices = [i for i, v in enumerate(_group_seg) if v == gi_]
                            coord_key_3p.append(torch.from_numpy(pos_segid[indices]).unsqueeze(0))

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

                    ## residue embed (10)
                    embed_vector = self.embed_model(torch.tensor(resname_key))

                    # add into list
                    embed_vector_list.append(embed_vector)
                    bond_scale_list.append(bond_scale)
                    angle_list_list.append(angle_list_)
                    torsion_list_list.append(torsion_list_)
                    contact_list_list.append(contact_list)
                    bond_vector_list.append(bond_vector.view(-1, 5, 3))
                    coord_key_list += coord_key
                    coord_key_list_3p += coord_key_3p
                
                # concat
                embed_vector = torch.cat(embed_vector_list,dim=0)
                bond_scale = torch.cat(bond_scale_list,dim=0)
                angle_list_ = torch.cat(angle_list_list,dim=0)
                torsion_list_ = torch.cat(torsion_list_list,dim=0)
                contact_list = torch.cat(contact_list_list,dim=0)
                bond_vector = torch.cat(bond_vector_list,dim=0)
                coord_key = coord_key_list
                coord_key_3p = coord_key_list_3p
                #
                CG_data['mol_name'] = i.split("/")[-1]
                total_node_scale.append((torch.cat([embed_vector, bond_scale, angle_list_, torsion_list_], dim=1).float()))
                total_node_vector.append(bond_vector.float())
                martini_structure, mask_list, ref_pos, ref_resname, ref_segid = cg_format_prediction(CG_data)
                mask_tensor = torch.zeros([martini_structure.shape[0],1])
                mask_tensor[mask_list] = 1
                total_mask_list.append(mask_tensor)
                total_martini_structure.append(martini_structure)
            except:
                print(traceback.format_exc())
                print(i.split("/")[-1] + " failed")

            gc.collect()

        if self.mode in ("pc4pn", "spn3"):
            return (torch.cat(total_node_scale, dim=0),
                    torch.cat(total_node_vector, dim=0),
                    torch.cat(total_mask_list, dim=0),
                    torch.cat(total_martini_structure, dim=0),
                    torch.cat(ref_pos, dim=0),
                    ref_resname,
                    ref_segid,
                    torch.cat(coord_key_3p, dim=0)
                )
        else:
            return (torch.cat(total_node_scale, dim=0), 
                    torch.cat(total_node_vector, dim=0), 
                    torch.cat(total_mask_list, dim=0),
                    torch.cat(total_martini_structure, dim=0),
                    torch.cat(ref_pos, dim=0),
                    ref_resname,
                    ref_segid,
                    []
                )


if __name__=="__main__":
    #dataset = NucleotideDataset_tensor('RNA/train', mode="martini", NA_type = "RNA")
    #torch.save(dataset, "RNA/rna_train_martini_dataset_final.pt")
    #print(len(dataset))


    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="martini", NA_type = "DNA")
    #dataset = NucleotideDataset_tensor('./DNA/dna_valid', mode="com", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_martini_dataset_pdb_final_sw.pt")
    print(len(dataset))

  
    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="com", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_com_dataset_pdb_final_sw.pt")
    print(len(dataset))

    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="c4p", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_c4p_dataset_pdb_final_sw.pt")
    print(len(dataset))

    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="c3p", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_c3p_dataset_pdb_final_sw.pt")
    print(len(dataset))

    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="p", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_p_dataset_pdb_final_sw.pt")
    print(len(dataset))

    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="pc4pn", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_pc4pn_dataset_pdb_final_sw.pt")
    print(len(dataset))

    dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_dna', mode="spn3", NA_type = "DNA")
    torch.save(dataset, "DNA/dna_train_spn3_dataset_pdb_final_sw.pt")
    print(len(dataset))


    # -------------------

    # dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode="martini", NA_type = "RNA")
    # torch.save(dataset, "RNA/rna_train_martini_dataset_pdb_final.pt")
    # print(len(dataset))

    # dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode="com", NA_type = "RNA")
    # torch.save(dataset, "RNA/rna_train_com_dataset_pdb_final.pt")
    # print(len(dataset))

    # dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode="c4p", NA_type = "RNA")
    # torch.save(dataset, "RNA/rna_train_c4p_dataset_pdb_final.pt")
    # print(len(dataset))

    # dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode="c3p", NA_type = "RNA")
    # torch.save(dataset, "RNA/rna_train_c3p_dataset_pdb_final.pt")
    # print(len(dataset))

    # dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode="p", NA_type = "RNA")
    # torch.save(dataset, "RNA/rna_train_p_dataset_pdb_final.pt")
    # print(len(dataset))



    # dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode="pc4pn", NA_type = "RNA")
    # torch.save(dataset, "RNA/rna_train_pc4pn_dataset_pdb_final.pt")
    # print(len(dataset))
    # pass
    from concurrent.futures import ProcessPoolExecutor
    import torch

    def build_and_save(mode):
        dataset = NucleotideDataset_tensor('../openfold_dataset_pdb/output_rna', mode=mode, NA_type="RNA")
        torch.save(dataset, f"RNA/rna_train_{mode}_dataset_pdb_final_sw.pt")
        #torch.save(dataset, f"RNA/rna_train_{mode}_dataset_distill_final.pt")
        return mode, len(dataset)

    modes = ["martini", "com", "c4p", "c3p", "p", "pc4pn"]

    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(build_and_save, mode) for mode in modes]
        for f in futures:
            mode, length = f.result()
            print(f"{mode}: {length}")


    
