import shutil
import os
import torch
from torch.utils.data import Dataset
from ribocg2all.dataloader import NucleotideDatasetPredictionCG
from torch.utils.data import DataLoader
from ribocg2all.models import structure_predictor
import time
import traceback
from ribocg2all.build_rigid_structure import align_fragment, align_fragment_fix
from ribocg2all.minimize import minimize_aa

class martini2aa:
    def __init__(self, model_path: str, device:str = "cpu"):
        # model setup
        model = structure_predictor(22, 9)
        model.to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        self.model = model
        self.device = device
    
    def inference_from_file(self, filename: str, output: str, minimization: bool = True):
        j = NucleotideDatasetPredictionCG(filename)
        data = j.__getitem__(0)
        batch_graph_valid = data['graph']
        cg_model = data['cg_data']
        #
        # prediction structure
        stage1_time = time.time()
        with torch.no_grad():
            pred_valid = self.model(batch_graph_valid)
        #
        # align structure and opt
        stage2_time = time.time()
        pred_str = align_fragment_fix(pred_valid, cg_model, output=output, mode = "opt")
        #
        # minimize 
        stage3_time = time.time()
        if minimization == True:
            minimize_aa(output)
        end_time = time.time()
        #
        # complete
        # inference time
        #print("="*30)
        #print(f"inference: {stage2_time - stage1_time}")
        #print(f"align and complete structure: {stage3_time - stage2_time}")
        #print(f"minimization: {end_time - stage3_time}")
        #print(f"total cost: {end_time - stage1_time}")
        #print("="*30)
        inference_time = {
            "inference": round(stage2_time - stage1_time, 3),
            "alignment": round(stage3_time - stage2_time, 3),
            "minimization": round(end_time - stage3_time, 3)
        }
        return inference_time

    def inference_from_tensor(self, martini_input: torch.Tensor, output: str, minimization: bool = True):
        pass


if __name__=="__main__":
    filename = "aa2martini.pdb"
    model2aa = martini2aa("../../martini2aa/weights/model_top_best_weights.pth", device = "cpu")
    inference_time = model2aa.inference_from_file(f"../../aa2martini/{filename}", "./aa2martini.pdb", minimization=True)
    print(inference_time)        