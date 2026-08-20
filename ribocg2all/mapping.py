import os
import atexit
import tempfile
import MDAnalysis as mda
import numpy as np
import shutil

def fix_duplicate_resids(input_path):
    """
    Return a PDB path guaranteed to have unique resids within each segment.

    If all segments already have unique resids the original path is returned
    unchanged (no file is written).  If duplicates are found, a temp PDB is
    written where each segment's residues are renumbered sequentially starting
    from that segment's original first resid, and that temp path is returned.
    The temp file is deleted automatically when the process exits.
    """
    u = mda.Universe(input_path)

    needs_fix = any(
        len(seg.residues.resids) != len(set(seg.residues.resids.tolist()))
        for seg in u.segments
    )
    if not needs_fix:
        return input_path

    # Renumber each segment sequentially from its original first resid
    for seg in u.segments:
        start = int(seg.residues.resids[0])
        seg.residues.resids = np.arange(start, start + len(seg.residues), dtype=int)

    # Write corrected PDB to a temp file
    fd, tmp_path = tempfile.mkstemp(suffix=".pdb")
    os.close(fd)
    atexit.register(os.unlink, tmp_path)   # auto-clean on process exit

    with open(tmp_path, "w") as f:
        for atom in u.atoms:
            chain = atom.segid[0] if atom.segid else "A"
            seg_field = (atom.segid[:4] if atom.segid else "    ")
            f.write(
                "ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain:1s}{resid:4d}    "
                "{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00      {segid:<4s}  A\n".format(
                    serial=int(atom.index) + 1,
                    name=atom.name,
                    resname=atom.resname,
                    chain=chain,
                    resid=int(atom.resid),
                    x=float(atom.position[0]),
                    y=float(atom.position[1]),
                    z=float(atom.position[2]),
                    segid=seg_field,
                )
            )

    print(f"[fix_duplicate_resids] duplicate resids detected, fixed copy written to {tmp_path}")
    return tmp_path


# Define mapping table
mapping_table = {
    "BB1": {"atoms": ['P', 'OP1', 'OP2', 'O5\'', 'O1P', 'O2P'], "bead_type": "Q0"},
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

    # Thymine
    "SC1_T": {"atoms": ['N1', 'C6'], "bead_type": "TN0"},
    "SC2_T": {"atoms": ['N3', 'C2', 'O2'], "bead_type": "TT2"},
    "SC3_T": {"atoms": ['C5', 'C4', 'O4', 'C7','C5M'], "bead_type": "TT3"},
}
#
def martini_mapping(path, mode="train", NA_type = "RNA", output_path=""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        #print(f"Segment ID: {seg.segid}")
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid}")
                # sidechain beads
                base_key = None
                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"

                atoms_name = atoms.names
                atoms_segid = atoms.segids
                atoms_coord = atoms.positions

                # backbone beads
                for bead_name in ['BB1', 'BB2', 'BB3']:
                    atoms_group = mapping_table[bead_name]["atoms"]
                    mask = np.isin(atoms_name, atoms_group)
                    selected_index = np.where(mask)[0]

                    names.append(bead_name)
                    types.append(bead_name)
                    segids.append(atoms_segid)
                    resids.append(resid)
                    index.append(bead_index)
                    resnames.append(resname)
                    segids_list += [chainid]
                    # 
                    # consider to BB1 condition
                    if resid == resid_start and bead_name == 'BB1':
                        cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0)) 
                    elif bead_name == 'BB1':
                        pre_atoms = u.select_atoms(f"segid {seg.segid} and resid {resid-1}") 
                        pre_atoms_name = pre_atoms.names
                        pre_mask = np.isin(pre_atoms_name, ['O3\''])
                        pre_selected_index = np.where(pre_mask)[0]
                        pre_atoms_coord = pre_atoms.positions[pre_selected_index]
                        concat = np.vstack((atoms_coord[selected_index,:], pre_atoms_coord))
                        cg_coords.append(np.mean(concat,axis=0))
                    else:
                        cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0)) 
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
                    resids.append(resid)
                    index.append(bead_index)
                    resnames.append(resname)
                    cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0))        
                    segids_list += [chainid]
                    bead_index += 1

                resid_index += 1
                resid_count += 1
        else:
            #print("not Nucleotides")
            pass
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def spn3_mapping(path, mode = "train", NA_type = "DNA", output_path=""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA",
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    p_atoms = mapping_table["BB1"]["atoms"]
    s_atoms = mapping_table["BB2"]["atoms"] + mapping_table["BB3"]["atoms"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        if len(seg.segid) > 1:
            chainid = "A"
        else:
            chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid

                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid}")

                base_key = None
                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U"
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T"
                    resname = "DT"

                atoms_name = atoms.names
                atoms_segid = atoms.segids
                atoms_coord = atoms.positions

                # P bead: phosphate group, borrowing previous residue's O3'
                mask = np.isin(atoms_name, p_atoms)
                selected_index = np.where(mask)[0]

                names.append("P")
                types.append("P")
                segids.append(atoms_segid)
                resids.append(resid)
                index.append(bead_index)
                resnames.append(resname)
                segids_list += [chainid]
                #
                if resid == resid_start:
                    cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0))
                else:
                    pre_atoms = u.select_atoms(f"segid {seg.segid} and resid {resid-1}")
                    pre_atoms_name = pre_atoms.names
                    pre_mask = np.isin(pre_atoms_name, ['O3\''])
                    pre_selected_index = np.where(pre_mask)[0]
                    pre_atoms_coord = pre_atoms.positions[pre_selected_index]
                    concat = np.vstack((atoms_coord[selected_index,:], pre_atoms_coord))
                    cg_coords.append(np.mean(concat,axis=0))
                bead_index += 1

                # S bead: whole sugar ring
                mask = np.isin(atoms_name, s_atoms)
                selected_index = np.where(mask)[0]
                names.append("S")
                types.append("S")
                segids.append(atoms_segid)
                resids.append(resid)
                index.append(bead_index)
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0))
                segids_list += [chainid]
                bead_index += 1

                # B bead: whole nucleobase ring (union of the martini SC* beads)
                filtered = [k for k in mapping_table if base_key in k]
                b_atoms = [a for k in filtered for a in mapping_table[k]["atoms"]]
                mask = np.isin(atoms_name, b_atoms)
                selected_index = np.where(mask)[0]
                names.append("B")
                types.append("B")
                segids.append(atoms_segid)
                resids.append(resid)
                index.append(bead_index)
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord[selected_index,:],axis=0))
                segids_list += [chainid]
                bead_index += 1

                resid_index += 1
                resid_count += 1
        else:
            #print("not Nucleotides")
            pass
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def cg_parser_format(path):
    u = mda.Universe(path)
    atoms = u.atoms

    # 整理成 data_dict
    data_dict = {
        "index": atoms.indices.tolist(),           # index
        "name": atoms.names.tolist(),              # name
        "resname": atoms.resnames.tolist(),        # resname
        "resids": atoms.resids.tolist(),           # resid
        "resindices": atoms.resindices.tolist(),   # unique per residue regardless of resid
        "coords": atoms.positions.copy(),          # coords
        'segids': atoms.segids.tolist()
    }
    return data_dict
#   
def com_mapping(path, mode = "train", NA_type = "RNA", output_path=""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        #print(f"Segment ID: {seg.segid}")
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass
                
                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and not name H*")

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"

                atoms_name = atoms.names
                atoms_coord = atoms.positions

                #atoms_resname = atoms.resnames
                names.append(atoms_name)
                index.append(resid_index)
                resids.append(resid)
                types.append("com")
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord, axis=0))
                segids_list.append(chainid)
                resid_index += 1
                resid_count += 1

        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #print(cg_coords.shape)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def c4p_mapping(path, mode = "train", NA_type = "RNA", output_path = ""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name C4\'")

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"


                atoms_name = atoms.names
                atoms_coord = atoms.positions
                #atoms_resname = atoms.resnames
                names.append(atoms_name[0])
                index.append(resid_index)
                resids.append(resid)
                types.append(atoms_name[0])
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord, axis=0))
                segids_list.append(chainid)
                resid_index += 1
                resid_count += 1
                
        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def c3p_mapping(path, mode = "train", NA_type = "RNA", output_path = ""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name C3\'")

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"

                atoms_name = atoms.names
                atoms_coord = atoms.positions
                #atoms_resname = atoms.resnames
                names.append(atoms_name[0])
                index.append(resid_index)
                resids.append(resid)
                types.append(atoms_name[0])
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord, axis=0))
                segids_list.append(chainid)
                resid_index += 1
                resid_count += 1
                
        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def pc4pn_mapping(path, mode = "train", NA_type = "RNA", output_path = ""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        if len(seg.segid) > 1:
            chainid = "A"
        else:
            chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"


                for atom_item in ["P", "C4'"]:
                    atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name {atom_item}")
                    if len(atoms) == 0:
                        atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name O5'")
                    if len(atoms) == 0:
                        raise ValueError(
                            f"pc4pn_mapping: no '{atom_item}' or 'O5'' atom found for "
                            f"segid={seg.segid} resid={resid} resname={resname} in {path}"
                        )
                    atoms_name = atoms.names
                    atoms_coord = atoms.positions
                    #atoms_resname = atoms.resnames
                    names.append(atoms_name[0])
                    index.append(bead_index)
                    resids.append(resid)
                    types.append(atoms_name[0])
                    resnames.append(resname)
                    cg_coords.append(atoms_coord[0])
                    segids_list.append(chainid)

                    bead_index += 1
                #
                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name N9")
                if len(atoms) == 0:
                    atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name N1")
                if len(atoms) == 0:
                    # Already-reduced CG input (e.g. prediction mode) may label
                    # the base bead generically as "N" instead of N9/N1.
                    atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name N")
                if len(atoms) == 0:
                    raise ValueError(
                        f"pc4pn_mapping: no 'N9'/'N1'/'N' atom found for "
                        f"segid={seg.segid} resid={resid} resname={resname} in {path}"
                    )
                atoms_name = atoms.names
                atoms_coord = atoms.positions
                #atoms_resname = atoms.resnames
                names.append(atoms_name[0])
                index.append(bead_index)
                resids.append(resid)
                types.append(atoms_name[0])
                resnames.append(resname)
                cg_coords.append(atoms_coord[0])
                segids_list.append(chainid)
                bead_index += 1  
                resid_index += 1
                
        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def p_mapping(path, mode = "train", NA_type = "RNA", output_path = ""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"


                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name P")
                if len(atoms) == 0:
                    atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name O5'")

                atoms_name = atoms.names
                atoms_coord = atoms.positions
                #atoms_resname = atoms.resnames
                names.append(atoms_name[0])
                index.append(resid_index)
                resids.append(resid)
                types.append(atoms_name[0])
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord, axis=0))
                segids_list.append(chainid)
                resid_index += 1
                resid_count += 1
                
        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
def o3p_mapping(path, mode = "train", NA_type = "RNA", output_path = ""):
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA", 
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid
                
                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name O3'")

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U" 
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T" 
                    resname = "DT"

                atoms_name = atoms.names
                atoms_coord = atoms.positions
                #atoms_resname = atoms.resnames
                names.append(atoms_name[0])
                index.append(resid_index)
                resids.append(resid)
                types.append(atoms_name[0])
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord, axis=0))
                segids_list.append(chainid)
                resid_index += 1
                resid_count += 1
                
        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
#
def custom_mapping(path, mode = "train", NA_type = "RNA", output_path = "", atom_name = "C4'"):
    """One CG bead per residue, picked directly by MDAnalysis atom-name selection.

    Same shape/behavior as c4p_mapping/o3p_mapping (single bead per residue,
    x_0_E=7 training group), except the bead atom is not hardcoded — pass any
    atom name present in the training PDBs (e.g. "C4'", "P", "C1'", "N9").
    """
    #
    cg_coords = []
    names = []
    types = []
    resids = []
    resnames = []
    segids = []
    segids_list = []
    index = []
    bead_index = 1
    resid_index = 1
    resid_count = 0
    #
    allowed_names = ["DG", "DC", "DT", "DA",
                     "A", "U", "C", "G",
                     "GUA", "ADE", "CYT", "URA", "THY"]
    #
    u = mda.Universe(path)
    for seg in u.segments:
        # Use the full segid as the chain key so that segments with multi-character
        # IDs (e.g. R000, R001) are kept separate in the data dict.
        chainid = seg.segid
        #print(f"Segment ID: {seg.segid}")
        resname_list = seg.residues.resnames
        if all(name in allowed_names for name in resname_list):
            resid_start = seg.residues.resids[0]
            resid_end = seg.residues.resids[-1]
            for res in seg.residues:
                resname = res.resname.upper()
                resid = res.resid

                # different mode
                if mode == "train":
                    if resid == resid_start or resid == resid_end:
                        continue
                elif mode == "directly":
                    if resid == resid_start:
                        continue
                else:
                    pass

                atoms = u.select_atoms(f"segid {seg.segid} and resid {resid} and name {atom_name}")
                if len(atoms) == 0:
                    raise ValueError(
                        f"custom_mapping: no '{atom_name}' atom found for "
                        f"segid={seg.segid} resid={resid} resname={resname} in {path}"
                    )

                if resname in ["A", "DA", "ADE"]:
                    base_key = "_A"
                    if NA_type == "RNA":
                        resname = "A"
                    else:
                        resname = "DA"
                elif resname in ["C", "DC", "CYT"]:
                    base_key = "_C"
                    if NA_type == "RNA":
                        resname = "C"
                    else:
                        resname = "DC"
                elif resname in ["G", "DG", "GUA"]:
                    base_key = "_G"
                    if NA_type == "RNA":
                        resname = "G"
                    else:
                        resname = "DG"
                elif resname in ["U", "URA"]:
                    base_key = "_U"
                    resname = "U"
                elif resname in ["DT", "THY"]:
                    base_key = "_T"
                    resname = "DT"


                atoms_name = atoms.names
                atoms_coord = atoms.positions
                #atoms_resname = atoms.resnames
                names.append(atoms_name[0])
                index.append(resid_index)
                resids.append(resid)
                types.append(atoms_name[0])
                resnames.append(resname)
                cg_coords.append(np.mean(atoms_coord, axis=0))
                segids_list.append(chainid)
                resid_index += 1
                resid_count += 1

        else:
            print("not Nucleotides")
    #
    cg_coords = np.array(cg_coords)
    #
    if len(cg_coords) == 0:
        return {}
    # write cg file
    if output_path != "":
        with open(output_path, "w") as f:
            for i in range(len(names)):
                line = "ATOM  {serial:5d} {name:^4s} {resName:>3s} {chainID:1s}{resSeq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bFactor:6.2f}           {element:>2s}".format(
                    serial=index[i],
                    name=types[i],
                    resName=resnames[i],
                    chainID=segids_list[i][:1],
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
        'segids': segids_list
    }

    return data_dict
#
