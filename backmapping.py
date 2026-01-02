from ribocg2all.cg2martini import cg2martini_inference
from ribocg2all.martini2aa import martini2aa
import argparse
import time
import traceback
from ribocg2all.dataloader import get_absolute_file_paths_listdir

# get file path
def get_parameter():
    parser = argparse.ArgumentParser(description="Back-mapping from Coarse-Grained to All-Atom")
    parser.add_argument("--input", type=str, required=True, help="Input PDB file path")
    parser.add_argument("--output_path", type=str, required=True, help="Output file path")
    parser.add_argument("--mode", type=str, required=True, help="CG representation style, including: martini, com, pc4pn, c4p, p, o3p")
    parser.add_argument("--min", type=bool, default=False, help="Minimization")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")

    args = parser.parse_args()

    info_dict = {
        "input": args.input,
        "output": args.output,
        "mode": args.mode,
        "min": args.min
    }

    return info_dict

# main script for backmapping
def run_backmapping(get_info: dict):
    input_name = get_info["input"]
    output_name = get_info["output"]
    mode = get_info["mode"]
    min_ = get_info["min"]
    device = get_info["device"]
    #
    if ".pdb" in input_name:
        input_name_path = [input_name]
    else:
        input_name_path = get_absolute_file_paths_listdir(input_name)    
        # filter .pdb
        input_name_path = [i for i in input_name_path if ".pdb" in i] 
    #
    start_time = time.time()
    #   
    model_martini2aa = martini2aa("weights/model_top_best_weights.pth", device="cpu")
    #
    # load model
    if mode == "com":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_com_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "c4p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_c4p_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "pc4pn":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_pc4pn_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_p_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "o3p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_o3p_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "c3p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_c3p_best_weights.pth", mapping_style = mode, device=device)
    else:
        ValueError("Error mode")
    #
    # inference
    for i in range(len(input_name_path)):
        try:
            output_cg_name = output_name + (input_name_path[i].split("/")[-1]).split(".pdb")[0] + "_cg.pdb"
            output_name_ = output_name + input_name_path[i].split("/")[-1]
            if mode in ["com", "c4p", "pc4pn", "p", "o3p", "c3p"]:
                cg_pos, runtime_all2martini = model_all2martini.inference(input_name_path[i], output_cg_name, schedule="linear")
                runtime_martini2aa = model_martini2aa.inference_from_file(output_cg_name, output_name_, minimization = min_)
            elif mode == "martini":
                runtime_martini2aa = model_martini2aa.inference_from_file(input_name_path[i], output_name_, minimization = min_)
            else:
                ValueError("Error mode")
        except:
            print(output_cg_name)
            print(traceback.format_exc())
            raise ValueError()

    end_time = time.time()
    print("=" * 30) 
    print("Total cost: {0}s".format(round(end_time - start_time, 3)))
    print("=" * 30)

if __name__ == "__main__":
   
    run_backmapping(
        {
            "input": "./test_data/4X4P_B_com.pdb",
            "output": "./",
            "mode": "com",
            "min": False,
            "device": "cpu"
        }
    )


    
