import MDAnalysis as mda
import numpy as np
import shutil

# 定義你的 mapping table
mapping_table = {
    "BB1": {"atoms": ['P', 'OP1', 'OP2', 'O5\''], "bead_type": "Q0"},
    "BB2": {"atoms": ['C5\'', 'O4\'', 'C4\''], "bead_type": "SN0"},
    "BB3": {"atoms": ['C3\'', 'C2\'', 'C1\''], "bead_type": "SNda"},
    
    # Adenine
    "SC1_A": {"atoms": ['N9', 'C4'], "bead_type": "TN0"},
    "SC2_A": {"atoms": ['C2', 'N3'], "bead_type": "TA2"},
    "SC3_A": {"atoms": ['C6', 'N6', 'N1'], "bead_type": "TA3"},
    "SC4_A": {"atoms": ['C8', 'N7', 'C5'], "bead_type": "TNa"},

    # Cytosine
    "SC1_C": {"atoms": ['N1', 'C6'], "bead_type": "TN0"},
    "SC2_C": {"atoms": ['N3', 'C2', 'O2'], "bead_type": "TY2"},
    "SC3_C": {"atoms": ['C5', 'C4', 'N4'], "bead_type": "TY3"},

    # Guanine
    "SC1_G": {"atoms": ['N9', 'C4'], "bead_type": "TN0"},
    "SC2_G": {"atoms": ['C2', 'N2', 'N3'], "bead_type": "TG2"},
    "SC3_G": {"atoms": ['C6', 'O6', 'N1'], "bead_type": "TG3"},
    "SC4_G": {"atoms": ['C8', 'N7', 'C5'], "bead_type": "TNa"},

    # Uracil
    "SC1_U": {"atoms": ['N1', 'C6'], "bead_type": "TN0"},
    "SC2_U": {"atoms": ['N3', 'C2', 'O2'], "bead_type": "TT2"},
    "SC3_U": {"atoms": ['C5', 'C4', 'O4'], "bead_type": "TT3"},
}
#
def martini_mapping(path, mode="train", output_path=""):
    u = mda.Universe(path)
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    for res in u.residues:
        resname = res.resname.upper()
        resid = res.resid

        if resname == "GUA":
            resname = "G"
        elif resname == "ADE":
            resname = "A"
        elif resname == "CYT":
            resname = "C"
        elif resname == "URA":
            resname = "U"

        if resname not in ('A', 'C', 'G', 'U'):
            continue

        if mode == "train":
            if resid_count == 0 or resid_count == len(u.residues)-1:
                resid_count += 1
                continue
        elif mode == "directly":
            if resid_count == 0:
                resid_count += 1
                continue
        else:
            pass
                
        # select atom group
        atoms = u.select_atoms(f"resid {resid}")
        
        # sidechain beads (依據不同的鹼基)
        base_key = None
        if resname == "A" or resname == "DA":
            base_key = "_A"
        elif resname == "C" or resname == "DC":
            base_key = "_C"
        elif resname == "G" or resname == "DG":
            base_key = "_G"
        elif resname == "U" or resname == "DU":
            base_key = "_U" 

        atoms_name = atoms.names
        atoms_segid = atoms.segids
        atoms_coord = atoms.positions

        # backbone beads
        for bead_name in ['BB1', 'BB2', 'BB3']:
            atoms_group = mapping_table[bead_name]["atoms"]
            mask = np.isin(atoms_name, atoms_group)
            selected_index = np.where(mask)[0]

            names.append(bead_name)
            #types.append(mapping_table[bead_name]["bead_type"])
            types.append(bead_name)
            segids.append(atoms_segid)
            resids.append(resid_index)
            index.append(bead_index)
            resnames.append(resname)
            # 
            # consider to BB1 condition
            if resid == 1 and bead_name == 'BB1':
                cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0)) 
            elif bead_name == 'BB1':
                pre_atoms = u.select_atoms(f"resid {resid-1}") 
                pre_atoms_name = pre_atoms.names
                pre_mask = np.isin(pre_atoms_name, ['O3\''])
                pre_selected_index = np.where(pre_mask)[0]
                pre_atoms_coord = pre_atoms.positions[pre_selected_index]
                concat = np.vstack((atoms_coord[selected_index,:], pre_atoms_coord))
                cg_coords.append(np.mean(concat,axis=0))
            else:
                cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0)) 
       
            #cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0))
            bead_index += 1

        # get sidechain mapping 
        filtered = [k for k in mapping_table if base_key in k]
        for bead_name in filtered:
            atoms_group = mapping_table[bead_name]["atoms"]

            mask = np.isin(atoms_name, atoms_group)
            selected_index = np.where(mask)[0]
            names.append(bead_name.split('_')[0])
            #types.append(mapping_table[bead_name]["bead_type"])
            types.append(bead_name.split('_')[0])
            segids.append(atoms_segid)
            resids.append(resid_index)
            index.append(bead_index)
            resnames.append(resname)
            cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0))        
        
            bead_index += 1

        resid_index += 1
        resid_count += 1
    cg_coords = np.array(cg_coords)
    #
    """
    if np.any(np.isnan(cg_coords[0])):
        atoms = u.select_atoms(f"resid 1")
        atoms_name = atoms.names
        print(atoms_name)
        atoms_group = ['O5\'']
        mask = np.isin(atoms_name, atoms_group)
        selected_index = np.where(mask)[0]
        cg_coords[0] = atoms.positions[selected_index,:]
    """
    #
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:>4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID="A",
                    resSeq=resids[i],
                    x=cg_coords[i,0],
                    y=cg_coords[i,1],
                    z=cg_coords[i,2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        
        print(f"✅ CG PDB 檔案已儲存：{output_path}")

    data_dict = {
        'index': index,
        'name': types,
        'resname': resnames,
        'resids': resids,
        'coords': cg_coords,
    }
    return data_dict

def c3_prime_mapping(path, output_path = ""):
    u = mda.Universe(path)
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    for res in u.residues:
        resname = res.resname.upper()
        resid = res.resid

        if resname == "GUA":
            resname = "G"
        elif resname == "ADE":
            resname = "A"
        elif resname == "CYT":
            resname = "C"
        elif resname == "URA":
            resname = "U"

        if resname not in ('A', 'C', 'G', 'U'):
            continue
                
        # select atom group
        atoms = u.select_atoms(f"resid {resid} and name C4'")
        
        atoms_name = atoms.names
        atoms_coord = atoms.positions
        #atoms_resname = atoms.resnames

        index.append(resid_index)
        resids.append(resid_index)
        types.append(atoms_name[0])
        resnames.append(resname)
        cg_coords.append(atoms_coord[0])
        resid_index += 1
    cg_coords = np.array(cg_coords)
    
    #
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(types)):
                line = "ATOM  {serial:5d} {name:>4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID="A",
                    resSeq=resids[i],
                    x=cg_coords[i,0],
                    y=cg_coords[i,1],
                    z=cg_coords[i,2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        
        print(f"✅ CG PDB 檔案已儲存：{output_path}")

    data_dict = {
        'index': index,
        'name': types,
        'resname': resnames,
        'resids': resids,
        'coords': cg_coords,
    }
    return data_dict

def c4_prime_mapping(path, output_path = ""):
    u = mda.Universe(path)
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    for res in u.residues:
        resname = res.resname.upper()
        resid = res.resid

        if resname == "GUA":
            resname = "G"
        elif resname == "ADE":
            resname = "A"
        elif resname == "CYT":
            resname = "C"
        elif resname == "URA":
            resname = "U"

        if resname not in ('A', 'C', 'G', 'U'):
            continue
                
        # select atom group
        atoms = u.select_atoms(f"resid {resid} and name C4'")
        
        atoms_name = atoms.names
        atoms_coord = atoms.positions
        #atoms_resname = atoms.resnames

        index.append(resid_index)
        resids.append(resid_index)
        types.append(atoms_name[0])
        resnames.append(resname)
        cg_coords.append(atoms_coord[0])
        resid_index += 1
    cg_coords = np.array(cg_coords)
    
    #
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(types)):
                line = "ATOM  {serial:5d} {name:>4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID="A",
                    resSeq=resids[i],
                    x=cg_coords[i,0],
                    y=cg_coords[i,1],
                    z=cg_coords[i,2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        
        print(f"✅ CG PDB 檔案已儲存：{output_path}")

    data_dict = {
        'index': index,
        'name': types,
        'resname': resnames,
        'resids': resids,
        'coords': cg_coords,
    }
    return data_dict

def p_c4_n_mapping(path, output_path = ""):
    u = mda.Universe(path)
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    for res in u.residues:
        resname = res.resname.upper()
        resid = res.resid

        if resname == "GUA":
            resname = "G"
        elif resname == "ADE":
            resname = "A"
        elif resname == "CYT":
            resname = "C"
        elif resname == "URA":
            resname = "U"

        if resname not in ('A', 'C', 'G', 'U'):
            continue
                
        # select atom group
        for atom_item in ["P", "C4'"]:
            atoms = u.select_atoms(f"resid {resid} and name {atom_item}")
            if len(atoms) == 0:
                atoms = u.select_atoms(f"resid {resid} and name O5'")
            atoms_name = atoms.names
            atoms_coord = atoms.positions
            #atoms_resname = atoms.resnames

            index.append(bead_index)
            resids.append(resid_index)
            types.append(atoms_name[0])
            resnames.append(resname)
            cg_coords.append(atoms_coord[0])

            bead_index += 1
        #
        atoms = u.select_atoms(f"resid {resid} and name N9")
        if len(atoms) == 0:
            atoms = u.select_atoms(f"resid {resid} and name N1")
        atoms_name = atoms.names
        atoms_coord = atoms.positions
        #atoms_resname = atoms.resnames

        index.append(bead_index)
        resids.append(resid_index)
        types.append(atoms_name[0])
        resnames.append(resname)
        cg_coords.append(atoms_coord[0])

        bead_index += 1  
        
        resid_index += 1
    cg_coords = np.array(cg_coords)
    #
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(types)):
                line = "ATOM  {serial:5d} {name:>4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID="A",
                    resSeq=resids[i],
                    x=cg_coords[i,0],
                    y=cg_coords[i,1],
                    z=cg_coords[i,2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        
        print(f"✅ CG PDB 檔案已儲存：{output_path}")

    data_dict = {
        'index': index,
        'name': types,
        'resname': resnames,
        'resids': resids,
        'coords': cg_coords,
    }
    return data_dict

def com_mapping(path, mode = "train", output_path=""):
    u = mda.Universe(path)
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    for res in u.residues:
        resname = res.resname.upper()
        resid = res.resid

        if resname == "GUA":
            resname = "G"
        elif resname == "ADE":
            resname = "A"
        elif resname == "CYT":
            resname = "C"
        elif resname == "URA":
            resname = "U"

        if resname not in ('A', 'C', 'G', 'U'):
            continue

        if mode == "train":
            if resid_count == 0 or resid_count == len(u.residues)-1:
                resid_count += 1
                continue
        elif mode == "directly":
            if resid_count == 0:
                resid_count += 1
                continue
        else:
            pass
                
        # select atom group
        atoms = u.select_atoms(f"resid {resid} and not name H*")
        
        atoms_name = atoms.names
        atoms_coord = atoms.positions
        #atoms_resname = atoms.resnames

        index.append(resid_index)
        resids.append(resid_index)
        types.append("com")
        resnames.append(resname)
        cg_coords.append(np.mean(atoms_coord, axis=0))
        resid_index += 1
        resid_count += 1
    cg_coords = np.array(cg_coords)
    
    #
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(types)):
                line = "ATOM  {serial:5d} {name:>4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID="A",
                    resSeq=resids[i],
                    x=cg_coords[i,0],
                    y=cg_coords[i,1],
                    z=cg_coords[i,2],
                    occupancy=1.00,
                    bFactor=0.00,
                    element="A"
                )
                f.write(line + "\n")
        
        print(f"✅ CG PDB 檔案已儲存：{output_path}")

    data_dict = {
        'index': index,
        'name': types,
        'resname': resnames,
        'resids': resids,
        'coords': cg_coords,
    }
    return data_dict


def cg_parser_format(path):
    u = mda.Universe(path)

    # 取全部原子
    atoms = u.atoms

    # 整理成 data_dict
    data_dict = {
        "index": atoms.indices.tolist(),       # 原子 index (從 0 開始)
        "name": atoms.names.tolist(),          # 原子名稱
        "resname": atoms.resnames.tolist(),    # 殘基名稱
        "resids": atoms.resids.tolist(),       # 殘基 ID
        "coords": atoms.positions.copy(),      # numpy array (N, 3)
    }
    return data_dict

if __name__=="__main__":
    #c4_prime = p_c4_n_mapping("../martini2aa/test_origin/3IYR_A.pdb", output_path = "p_c4_n.pdb")
    com = com_mapping("../../martini2aa/test_origin/4X4P_B.pdb", output_path = "../test_data/4X4P_B_com.pdb", mode="prediction")
