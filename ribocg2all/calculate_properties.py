import numpy as np
import torch
from Bio.PDB.vectors import calc_angle, calc_dihedral, Vector
import math

def calculate_triangle_properties(pos_list):
    """
    計算由三個三維座標點組成的三角形的邊長與角度。

    Args:
        p1 (tuple): 第一個點的座標 (x, y, z)。
        p2 (tuple): 第二個點的座標 (x, y, z)。
        p3 (tuple): 第三個點的座標 (x, y, z)。

    Returns:
        tuple: 包含邊長和角度的字典。
        例如：({'a': 5.0, 'b': 5.0, 'c': 5.0}, {'A': 60.0, 'B': 60.0, 'C': 60.0})
    """

    p1 = pos_list[0]
    p2 = pos_list[1]
    p3 = pos_list[2]
    
    # 計算邊長
    def _distance(p_a, p_b):
        return math.sqrt((p_b[0] - p_a[0])**2 + (p_b[1] - p_a[1])**2 + (p_b[2] - p_a[2])**2)

    a = _distance(p2, p3)  # 邊 a 對應點 A
    b = _distance(p1, p3)  # 邊 b 對應點 B
    c = _distance(p1, p2)  # 邊 c 對應點 C

    #sides = {'a': a, 'b': b, 'c': c}

    # 計算角度（使用餘弦定理）
    def _angle(side1, side2, opposite_side):
        if side1 == 0 or side2 == 0:
            return 0  # 避免除以零錯誤
        cos_angle = (side1**2 + side2**2 - opposite_side**2) / (2 * side1 * side2)
        # 由於浮點數誤差，確保 cos_angle 介於 -1.0 和 1.0 之間
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return math.acos(cos_angle)

    A = _angle(b, c, a)  # 角度 A
    B = _angle(a, c, b)  # 角度 B
    C = _angle(a, b, c)  # 角度 C

    #angles = {'A': A, 'B': B, 'C': C}

    return torch.tensor([a, b, c, A, B, C])

def calculate_4points_properties(pos_list):
    """
    計算由三個三維座標點組成的三角形的邊長與角度。

    Args:
        p1 (tuple): 第一個點的座標 (x, y, z)。
        p2 (tuple): 第二個點的座標 (x, y, z)。
        p3 (tuple): 第三個點的座標 (x, y, z)。

    Returns:
        tuple: 包含邊長和角度的字典。
        例如：({'a': 5.0, 'b': 5.0, 'c': 5.0}, {'A': 60.0, 'B': 60.0, 'C': 60.0})
    """

    p1 = pos_list[0]
    p2 = pos_list[1]
    p3 = pos_list[2]
    p4 = pos_list[3]
    
    # 計算邊長
    def _distance(p_a, p_b):
        return math.sqrt((p_b[0] - p_a[0])**2 + (p_b[1] - p_a[1])**2 + (p_b[2] - p_a[2])**2)
    # 計算角度（使用餘弦定理）
    def _angle(side1, side2, opposite_side):
        if side1 == 0 or side2 == 0:
            return 0  # 避免除以零錯誤
        cos_angle = (side1**2 + side2**2 - opposite_side**2) / (2 * side1 * side2)
        # 由於浮點數誤差，確保 cos_angle 介於 -1.0 和 1.0 之間
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return math.acos(cos_angle)
    #
    # bond length
    a = _distance(p2, p3) # 2-3
    b = _distance(p1, p3) # 1-3
    c = _distance(p1, p2) # 1-2
    d = _distance(p1, p4) # 1-4
    e = _distance(p2, p4) # 2-4
    f = _distance(p3, p4) # 3-4
    # angle 
    A = _angle(c, b, a)
    B = _angle(c, a, b)
    C = _angle(a, b, c)
    D = _angle(c, d, e)
    E = _angle(c, e, d)
    F = _angle(d, e, c)
    G = _angle(b, d, f)
    H = _angle(b, f, d)
    I = _angle(d, f, b)
    J = _angle(a, e, f)
    K = _angle(a, f, e)
    L = _angle(e, f, a)
    # torsion
    pos_np = np.array(pos_list)
    vectors = [Vector(coord) for coord in pos_np]
    M = calc_dihedral(vectors[0], vectors[1], vectors[2], vectors[3])
    N = calc_dihedral(vectors[1], vectors[2], vectors[3], vectors[0])
    O = calc_dihedral(vectors[2], vectors[3], vectors[0], vectors[1])
    P = calc_dihedral(vectors[3], vectors[0], vectors[1], vectors[2])
    #
    return torch.tensor([a, b, c, d, e, f,
                        A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P])

def calculate_angles_and_dihedrals(coordinates):
    """
    计算给定三维坐标序列中的键角和二面角。

    Args:
        coordinates (np.ndarray): 一个形状为 [N, 3] 的NumPy数组，
                                  其中 N 是点的数量，3 代表 (x, y, z) 坐标。
                                  至少需要3个点来计算角度，至少需要4个点来计算旋转角。

    Returns:
        tuple: 包含两个列表的元组 (bond_angles, dihedral_angles)。
               bond_angles (list): 存储所有按顺序计算的键角（弧度）。
               dihedral_angles (list): 存储所有按顺序计算的二面角（弧度）。
    """

    num_points = coordinates.shape[0]

    if num_points < 3:
        raise ValueError("至少需要3个点来计算键角。")
    # 警告可以保留，或者根据需求改为 raise ValueError
    if num_points < 4:
        print("警告: 点数少于4个，无法计算二面角。")

    bond_angles = []
    dihedral_angles = []

    # 定义一个小的epsilon值来处理除以零的情况
    EPSILON = 1e-8 

    # --- 计算键角 (1-2-3) ---
    # 对于点P1-P2-P3，计算以P2为顶点的夹角
    for i in range(num_points - 2):
        p1 = coordinates[i]
        p2 = coordinates[i+1]
        p3 = coordinates[i+2]

        # 向量 P2P1 和 P2P3
        v1 = p1 - p2
        v2 = p3 - p2

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        # 检查向量范数是否接近于零，以避免除以零
        if norm_v1 < EPSILON or norm_v2 < EPSILON:
            # 如果任一向量为零向量，则无法计算有效角度。
            # 这里选择添加 NaN 或跳过，取决于您的需求。
            # 常见做法是添加 NaN 或者一个特定的标志值。
            bond_angles.append(torch.tensor(np.nan)) 
            continue # 跳过当前循环迭代
        
        dot_product = np.dot(v1, v2)
        
        # 确保 cosine 值在 [-1, 1] 范围内，防止浮点误差导致 arccos 错误
        cosine_angle = np.clip(dot_product / (norm_v1 * norm_v2), -1.0, 1.0)
        angle = np.arccos(cosine_angle) # 弧度

        bond_angles.append(torch.tensor(angle))

    # --- 计算二面角 (1-2-3-4) ---
    # 对于点P1-P2-P3-P4，计算平面(P1,P2,P3)和平面(P2,P3,P4)之间的夹角
    for i in range(num_points - 3):
        p1 = coordinates[i]
        p2 = coordinates[i+1]
        p3 = coordinates[i+2]
        p4 = coordinates[i+3]

        # 定义构成平面的向量
        b1 = p2 - p1 # P1P2 向量
        b2 = p3 - p2 # P2P3 向量 (共同的键)
        b3 = p4 - p3 # P3P4 向量

        # 检查共同键向量 b2 是否为零向量
        norm_b2 = np.linalg.norm(b2)
        if norm_b2 < EPSILON:
            dihedral_angles.append(torch.tensor(np.nan))
            continue # 跳过当前循环迭代

        b2_unit = b2 / norm_b2

        # 计算法向量 n1 = b1 x b2 和 n2 = b2 x b3
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)

        norm_n1 = np.linalg.norm(n1)
        norm_n2 = np.linalg.norm(n2)
        
        # 检查法向量是否接近于零向量 (表示点共线或共面)
        if norm_n1 < EPSILON or norm_n2 < EPSILON:
            dihedral_angles.append(torch.tensor(np.nan))
            continue # 跳过当前循环迭代

        # 计算二面角的方法之一：使用 atan2 获取带符号的角度
        # 详见 "Dihedral Angle Calculation" 或 "Proper Dihedral Angle"
        # y = (n1 x n2) . b2_unit
        # x = n1 . n2
        y = np.dot(np.cross(n1, n2), b2_unit)
        x = np.dot(n1, n2)

        dihedral_angle = np.arctan2(y, x) # 弧度，范围 (-pi, pi]

        dihedral_angles.append(torch.tensor(dihedral_angle))

    return torch.stack(bond_angles), torch.stack(dihedral_angles)

def calculate_angles_and_torsions2(coordinates: np.ndarray):
    """
    依照順序計算一系列 3D 座標點之間的角度和扭轉角（二面角）。

    Args:
        coordinates (np.ndarray): 一個形狀為 [L, 3] 的 NumPy 陣列，
                                  其中 L 是點的數量，3 代表 (x, y, z) 座標。

    Returns:
        tuple: 包含兩個列表的元組：
               - angles (list): 依照順序計算出的所有角度（弧度）。
                                每個角度由 `P_i, P_{i+1}, P_{i+2}` 三點形成。
               - torsions (list): 依照順序計算出的所有扭轉角（弧度）。
                                  每個扭轉角由 `P_i, P_{i+1}, P_{i+2}, P_{i+3}` 四點形成。
    Raises:
        ValueError: 如果輸入的座標陣列形狀不正確，或點的數量不足以計算角度/扭轉角。
    """
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("輸入的座標陣列必須是 [L, 3] 的形狀。")

    num_points = coordinates.shape[0]
    angles = []
    torsions = []

    # 將 NumPy 座標轉換為 Biopython Vector 物件列表
    # Biopython 1.78+ 版本可以直接從 NumPy 陣列創建 Vector
    vectors = [Vector(coord) for coord in coordinates]

    # 計算角度 (需要至少三個點)
    if num_points < 3:
        print("點的數量少於 3 個，無法計算任何角度。")
    else:
        for i in range(num_points - 2):
            # 角度由 P_i, P_{i+1}, P_{i+2} 三點形成，以 P_{i+1} 為頂點
            angle = calc_angle(vectors[i], vectors[i+1], vectors[i+2])
            angles.append(torch.tensor(angle))

    # 計算扭轉角 (需要至少四個點)
    if num_points < 4:
        print("點的數量少於 4 個，無法計算任何扭轉角。")
    else:
        for i in range(num_points - 3):
            # 扭轉角由 P_i, P_{i+1}, P_{i+2}, P_{i+3} 四點形成
            torsion = calc_dihedral(vectors[i], vectors[i+1], vectors[i+2], vectors[i+3])
            torsions.append(torch.tensor(torsion))

    return torch.stack(angles), torch.stack(torsions)

def analyze_molecular_geometry(coordinates):
    """
    提供一個工具函式來分析原子座標的鍵長、鍵角和二面角。

    參數:
    coordinates (np.array): 一個形狀為 [l, 3] 的 NumPy 陣列，
                            其中 l 是原子數量，3 是 [x, y, z] 座標。

    回傳:
    dict: 一個字典，包含計算鍵長、鍵角和二面角的函式。
          使用範例：
          calculator = analyze_molecular_geometry(my_coords_tensor)
          bond_len = calculator['bond_length'](atom_idx1, atom_idx2)
          angle = calculator['angle'](atom_idx1, atom_idx2, atom_idx3)
          torsion_angle = calculator['torsion_angle'](atom_idx1, atom_idx2, atom_idx3, atom_idx4)
    """

    # --- 內部輔助函式 (與之前提供的相同，但它們會直接從 coordinates 獲取數據) ---

    def _calculate_angle(idx1, idx2, idx3):
        """計算三個指定原子索引形成的鍵角 (以中間原子 idx2 為頂點)。"""
        atom1_coords = coordinates[idx1]
        atom2_coords = coordinates[idx2]
        atom3_coords = coordinates[idx3]

        vec_BA = atom1_coords - atom2_coords
        vec_BC = atom3_coords - atom2_coords

        dot_product = np.dot(vec_BA, vec_BC)
        norm_BA = np.linalg.norm(vec_BA) + 1e-8
        norm_BC = np.linalg.norm(vec_BC) + 1e-8

        #if norm_BA == 0 or norm_BC == 0:
        #    return np.nan # 處理點重合的情況

        cos_theta = dot_product / (norm_BA * norm_BC)
        angle_rad = np.arccos(np.clip(cos_theta, -1.0, 1.0))
        return np.degrees(angle_rad)

    def _calculate_torsion_angle(idx1, idx2, idx3, idx4):
        """計算四個指定原子索引形成的二面角 (idx1-idx2-idx3-idx4)。"""
        a = coordinates[idx1]
        b = coordinates[idx2]
        c = coordinates[idx3]
        d = coordinates[idx4]

        v1 = b - a
        v2 = c - b
        v3 = d - c

        n1 = np.cross(v1, v2)
        n2 = np.cross(v2, v3)

        n1_norm = np.linalg.norm(n1) + 1e-8
        n2_norm = np.linalg.norm(n2) + 1e-8

        #if n1_norm == 0 or n2_norm == 0:
        #    return np.nan # 處理共線點的情況

        n1 = n1 / n1_norm
        n2 = n2 / n2_norm

        cos_theta = np.dot(n1, n2)
        cos_theta = np.clip(cos_theta, -1.0, 1.0) # 避免浮點數誤差

        sin_theta = np.dot(np.cross(n1, n2), v2 / np.linalg.norm(v2)) # 確保正確的符號

        angle_rad = np.arctan2(sin_theta, cos_theta)
        return np.degrees(angle_rad)

    # 回傳一個字典，其中包含可以使用的函式
    return {
        'angle': _calculate_angle,
        'torsion_angle': _calculate_torsion_angle
    }

def get_molecular_geometry_lists(coordinates):
    """
    根據提供的定義列表，依序計算並回傳鍵長、鍵角和二面角。

    參數:
    coordinates (np.array): 一個形狀為 [l, 3] 的 NumPy 陣列，代表所有原子的 [x, y, z] 座標。
    bond_definitions (list of tuples): 一個列表，每個元素是一個包含兩個原子索引的元組，
                                      例如：[(idx1, idx2), (idx3, idx4), ...]。
                                      如果為 None 或空列表，則不計算鍵長。
    angle_definitions (list of tuples): 一個列表，每個元素是一個包含三個原子索引的元組，
                                       例如：[(idx1, idx2, idx3), ...]。
                                       如果為 None 或空列表，則不計算鍵角。
    torsion_definitions (list of tuples): 一個列表，每個元素是一個包含四個原子索引的元組，
                                         例如：[(idx1, idx2, idx3, idx4), ...]。
                                         如果為 None 或空列表，則不計算二面角。

    回傳:
    tuple: 包含三個列表的元組 (bond_lengths_list, angles_list, torsion_angles_list)。
    """
    angle_definitions, torsion_definitions = generate_sequences(coordinates)

    if angle_definitions is None:
        angle_definitions = []
    if torsion_definitions is None:
        torsion_definitions = []

    calculator = analyze_molecular_geometry(coordinates)

    angles_list = []
    for angle_def in angle_definitions:
        idx1, idx2, idx3 = angle_def
        angle = calculator['angle'](idx1, idx2, idx3)
        angles_list.append(torch.tensor(angle))

    torsion_angles_list = []
    for torsion_def in torsion_definitions:
        idx1, idx2, idx3, idx4 = torsion_def
        torsion = calculator['torsion_angle'](idx1, idx2, idx3, idx4)
        torsion_angles_list.append(torch.tensor(torsion))

    return torch.stack(angles_list), torch.stack(torsion_angles_list)

def generate_sequences(data_input):
    """
    根據輸入 [l, 3] 生成三種不同長度的序列列表。

    Args:
        data_input (list): 包含兩個元素的列表，第一個元素是 'l' (序列的上限)，
                           第二個元素是 '3' (表示需要生成三種不同長度的序列)。

    Returns:
        tuple: 包含三個列表的元組，分別是：
               1. 長度為 2 的序列列表
               2. 長度為 3 的序列列表
               3. 長度為 4 的序列列表
    """
    l = len(data_input) # 從輸入中取出 l
    
    output_len_3 = []
    output_len_4 = []

    # 生成長度為 3 的序列 (i, i+1, i+2)
    for i in range(l - 2): # 循環到 l-3，因為最後一個元素是 l-2
        output_len_3.append((i, i + 1, i + 2))

    # 生成長度為 4 的序列 (i, i+1, i+2, i+3)
    for i in range(l - 3): # 循環到 l-4，因為最後一個元素是 l-3
        output_len_4.append((i, i + 1, i + 2, i + 3))

    return output_len_3, output_len_4

def calculate_neighbors_within_cutoff(coords, cutoff_distance=10.0):
    """
    計算一個 N x 3 座標陣列中每個點有多少個其他點在指定的截止值範圍內。

    Args:
        coords (np.ndarray): 一個 N x 3 的 NumPy 陣列，代表 N 個點的三維座標。
        cutoff_distance (float): 距離的截止值 (例如，10.0 對應 10Å)。

    Returns:
        tuple: 包含兩個元素的元組：
               - pairwise_dist_matrix (np.ndarray): N x N 的距離對矩陣。
               - neighbor_counts (np.ndarray): 一個 N 維的陣列，
                 其中 neighbor_counts[i] 表示點 i 有多少個鄰居在截止值範圍內。
    """
    coords = np.vstack(coords)
    if coords.shape[1] != 3:
        raise ValueError("輸入的 'coords' 陣列必須是 N x 3 的形狀，代表三維座標。")
    if coords.ndim != 2:
        raise ValueError("輸入的 'coords' 陣列必須是二維的 (N x 3)。")

    num_points = coords.shape[0]

    # 計算歐幾里得距離對矩陣
    # 這裡仍然推薦使用 scipy.spatial.distance.cdist 以提高效率
    try:
        from scipy.spatial.distance import cdist
        pairwise_dist_matrix = cdist(coords, coords, 'euclidean')
    except ImportError:
        print("警告：未安裝 SciPy，將使用手動計算距離矩陣 (效率較低)。建議安裝 SciPy 以提高性能。")
        pairwise_dist_matrix = np.zeros((num_points, num_points))
        for i in range(num_points):
            for j in range(num_points):
                pairwise_dist_matrix[i, j] = np.linalg.norm(coords[i] - coords[j])

    # 初始化一個陣列來儲存每個點的鄰居數量
    neighbor_counts = np.zeros(num_points, dtype=int)

    # 遍歷每個點，計算其在截止值範圍內的鄰居數量
    for i in range(num_points):
        # 獲取當前點 i 到所有其他點的距離
        distances_from_i = pairwise_dist_matrix[i, :]

        # 找出這些距離中，哪些是小於或等於截止值，並且不等於 0 (排除點本身)
        # np.sum() 會計算 True 的數量
        count_for_i = np.sum((distances_from_i <= cutoff_distance) & (distances_from_i > 0))
        
        neighbor_counts[i] = count_for_i

    return torch.from_numpy(pairwise_dist_matrix), torch.from_numpy(neighbor_counts)

def get_first_three_indices_flat_list(data_list):
    """
    從數字列表中找出每個不同數字區塊的起始位置，
    並為每個區塊返回其前三個元素的索引，所有索引合併成一個單一列表。

    Args:
        data_list (list): 輸入的數字列表，例如 [1,1,1,1,1,1,1,2,2,2,2,2,3,3,3,,3,3,4,4,4,4....]

    Returns:
        list: 包含所有符合條件的數字區塊的前三個索引的單一列表。
              例如：[0, 1, 2, 7, 8, 9, 12, 13, 14, ...]
    """
    if not data_list:
        return []

    result_indices = [] # 改變這裡，直接儲存索引
    current_value = None
    start_index = -1
    count = 0

    for i, item in enumerate(data_list):
        if item != current_value:
            # 數字變了，表示進入新的數字區塊
            if current_value is not None:
                # 如果是舊的區塊，我們在這裡決定如何處理其結果
                if count >= 3:
                    # 將前三個索引添加到結果列表中
                    result_indices.extend([start_index, start_index + 1, start_index + 2])
                
            # 重置為新的數字區塊
            current_value = item
            start_index = i
            count = 1
        else:
            # 數字相同，繼續計數
            count += 1
    
    # 處理列表末尾的最後一個數字區塊
    if current_value is not None and count >= 3:
        result_indices.extend([start_index, start_index + 1, start_index + 2])

    return result_indices

def calculate_bond_properties(coords):
    """
    計算一系列相鄰原子座標之間的偽鍵長度和單位向量。

    Args:
        coords (np.ndarray): 相鄰原子座標的 NumPy 數組，形狀為 [l, 3]，
                             其中 l 是原子數量，3 是三維座標 (x, y, z)。

    Returns:
        tuple: 包含兩個 NumPy 數組的元組：
               - pseudo_bond_lengths (np.ndarray): 偽鍵長度，形狀為 [l, 4]。
                 對於 i=0 (在圖片中是 i-3)，長度 b_i-2 和 b_i-1 為 0。
                 對於 i=1 (在圖片中是 i-2)，長度 b_i-2 為 0。
                 對於 i=0 (原子的索引0)，輸出為 [0, 0, length_0_1, length_0_2]
                 對於 i=1 (原子的索引1)，輸出為 [0, length_1_2, length_1_3, length_1_4]
                 (這裡的 length_i_j 指的是原子 i 和原子 j 之間的實際長度)

               - pseudo_bond_vectors (np.ndarray): 偽鍵單位向量，形狀為 [l, 12]。
                 對於 i=0 (在圖片中是 i-3)，向量 b_i-2 和 b_i-1 為 0。
                 對於 i=1 (在圖片中是 i-2)，向量 b_i-2 為 0。
                 每個向量是 3 個分量 (x, y, z)，所以 4 個向量就是 12 個分量。
                 對於 i=0 (原子的索引0)，輸出為 [0,0,0, 0,0,0, unit_vec_0_1_x,y,z, unit_vec_0_2_x,y,z]
                 對於 i=1 (原子的索引1)，輸出為 [0,0,0, unit_vec_1_2_x,y,z, unit_vec_1_3_x,y,z, unit_vec_1_4_x,y,z]
                 (這裡的 unit_vec_i_j 指的是從原子 i 指向原子 j 的單位向量)
    """
    coords = np.vstack(coords)
    l = coords.shape[0]

    # 初始化結果張量，用零填充
    pseudo_bond_lengths = np.zeros((l, 4), dtype=np.float32)
    pseudo_bond_vectors = np.zeros((l, 12), dtype=np.float32)

    for i in range(l):
        # 根據圖片中的標示，計算相應的偽鍵 (pseudo-bonds)

        # b_i-2: 從 i-2 到 i
        if i >= 2:
            vec_i_minus_2_to_i = coords[i] - coords[i-2]
            length_i_minus_2_to_i = np.linalg.norm(vec_i_minus_2_to_i)
            pseudo_bond_lengths[i, 0] = length_i_minus_2_to_i
            if length_i_minus_2_to_i > 1e-6: # 避免除以零
                pseudo_bond_vectors[i, 0:3] = vec_i_minus_2_to_i / length_i_minus_2_to_i

        # b_i-1: 從 i-1 到 i
        if i >= 1:
            vec_i_minus_1_to_i = coords[i] - coords[i-1]
            length_i_minus_1_to_i = np.linalg.norm(vec_i_minus_1_to_i)
            pseudo_bond_lengths[i, 1] = length_i_minus_1_to_i
            if length_i_minus_1_to_i > 1e-6:
                pseudo_bond_vectors[i, 3:6] = vec_i_minus_1_to_i / length_i_minus_1_to_i

        # b_i+1: 從 i 到 i+1
        if i < l - 1:
            vec_i_to_i_plus_1 = coords[i+1] - coords[i]
            length_i_to_i_plus_1 = np.linalg.norm(vec_i_to_i_plus_1)
            pseudo_bond_lengths[i, 2] = length_i_to_i_plus_1
            if length_i_to_i_plus_1 > 1e-6:
                pseudo_bond_vectors[i, 6:9] = vec_i_to_i_plus_1 / length_i_to_i_plus_1

        # b_i+2: 從 i 到 i+2
        if i < l - 2:
            vec_i_to_i_plus_2 = coords[i+2] - coords[i]
            length_i_to_i_plus_2 = np.linalg.norm(vec_i_to_i_plus_2)
            pseudo_bond_lengths[i, 3] = length_i_to_i_plus_2
            if length_i_to_i_plus_2 > 1e-6:
                pseudo_bond_vectors[i, 9:12] = vec_i_to_i_plus_2 / length_i_to_i_plus_2

    return torch.from_numpy(pseudo_bond_lengths), torch.from_numpy(pseudo_bond_vectors)

def get_graph_edge_index_pairs(distance_matrix, cutoff_distance=10.0):
    """
    從距離配對矩陣中獲取在指定截止距離內，排除自身的圖邊緣索引對。

    Args:
        distance_matrix (torch.Tensor): 距離配對矩陣，形狀為 [N, N]。
        cutoff_distance (float): 距離截止值（閾值），單位為埃。

    Returns:
        torch.Tensor: 圖邊緣索引對，形狀為 (2, num_edge)。
                      第一行是源節點索引，第二行是目標節點索引。
    """

    # 1. 找出所有距離小於截止距離的元素
    # 這會返回一個布林張量 (True/False)
    adj_matrix = distance_matrix <= cutoff_distance

    # 2. 排除自環 (self-loops)
    # 將對角線元素設置為 False，因為距離自己是 0，肯定小於截止值，但我們不希望自環。
    adj_matrix.fill_diagonal_(False)

    # 3. 獲取非零元素的索引 (即 True 的位置)
    # torch.nonzero() 會返回一個 [num_true_elements, 2] 的張量
    # 其中每一行是 (row_index, col_index)，代表一個邊 (源節點, 目標節點)
    # .t() 進行轉置，得到 (2, num_edge)
    edge_index = torch.nonzero(adj_matrix, as_tuple=False).t()

    edge_scale = []
    for i in range(edge_index.size()[1]):
        if abs(edge_index[0][i] - edge_index[1][i]) == 1:
            edge_scale.append(torch.tensor([1,0]))
        else:
            edge_scale.append(torch.tensor([0,1]))
    edge_scale = torch.stack(edge_scale)
    return edge_scale, edge_index

def check_consecutive_unique_values(data_list):
    """
    這個函數會先將列表中的重複元素去除，然後檢查剩下的唯一值是否連續。
    
    例如:
    [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4] -> [1, 2, 3, 4] -> True
    [1, 1, 2, 2, 4, 4] -> [1, 2, 4] -> False
    """
    # 步驟 1: 去除重複元素並排序
    # 使用 set() 快速去除重複，然後轉回 list 並排序以確保順序正確
    unique_sorted_list = sorted(list(set(data_list)))

    # 步驟 2: 檢查唯一值數列是否連續
    # 我們可以檢查列表中的每個元素是否等於前一個元素 + 1
    # 如果列表長度小於 2，則我們認為它是連續的
    if len(unique_sorted_list) < 2:
        return True
    
    # 檢查是否連續
    for i in range(1, len(unique_sorted_list)):
        if unique_sorted_list[i] != unique_sorted_list[i-1] + 1:
            return False
            
    return True

def transform_points(pos):
    """
    將三個點平移和旋轉，使 p1 在原點，p2 在 x 軸，p3 在 xy 平面。

    Args:
        p1 (np.array): 第一個點的座標 (3x1)。
        p2 (np.array): 第二個點的座標 (3x1)。
        p3 (np.array): 第三個點的座標 (3x1)。

    Returns:
        tuple: 轉換後的三個點 (p1_new, p2_new, p3_new)。
    """
    # 步驟 1: 平移 p1 到原點
    p1 = pos[0]
    p2 = pos[1]
    p3 = pos[2]

    translation_vector = -p1
    p1_prime = p1 + translation_vector
    p2_prime = p2 + translation_vector
    p3_prime = p3 + translation_vector

    # 步驟 2: 旋轉系統，使 p2_prime 落在 x 軸
    # 建立 p2_prime 的單位向量
    v2_norm = np.linalg.norm(p2_prime)
    if v2_norm == 0:
        # 如果 p1 和 p2 是同一個點，無法對齊到 x 軸，直接返回
        return p1_prime, p2_prime, p3_prime
    
    v2_unit = p2_prime / v2_norm
    
    # 找出 p2_prime 向量和 x 軸之間的旋轉軸和角度
    x_axis = np.array([1, 0, 0])
    
    # 叉積計算旋轉軸
    axis = np.cross(v2_unit, x_axis)
    axis_norm = np.linalg.norm(axis)
    
    if axis_norm == 0:
        # 向量已在 x 軸上，不需要旋轉
        angle = 0.0
    else:
        # 點積計算旋轉角度
        dot_product = np.dot(v2_unit, x_axis)
        angle = np.arccos(np.clip(dot_product, -1.0, 1.0))

    # 使用 Rodrigues' rotation formula 建立旋轉矩陣
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    R1 = np.identity(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)

    # 應用第一次旋轉
    p1_double_prime = R1 @ p1_prime
    p2_double_prime = R1 @ p2_prime
    p3_double_prime = R1 @ p3_prime

    # 步驟 3: 旋轉系統，使 p3_double_prime 落在 xy 平面
    # 繞 x 軸旋轉，使 z 座標為 0
    y_coord = p3_double_prime[1]
    z_coord = p3_double_prime[2]
    
    if y_coord == 0 and z_coord == 0:
      # 如果 p3_double_prime 已經在 x 軸上，則旋轉角度為0
      angle2 = 0.0
    else:
      # 找出旋轉角度
      angle2 = np.arctan2(-z_coord, y_coord)
    
    # 建立繞 x 軸的旋轉矩陣
    R2 = np.array([[1, 0, 0],
                   [0, np.cos(angle2), -np.sin(angle2)],
                   [0, np.sin(angle2), np.cos(angle2)]])

    # 應用第二次旋轉
    p1_final = R2 @ p1_double_prime
    p2_final = R2 @ p2_double_prime
    p3_final = R2 @ p3_double_prime
    
    return [p1_final, p2_final, p3_final]