from ribocg2all.cg2martini_ import cg2martini_inference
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
        model_all2martini = cg2martini_inference("weights/model_fm_rand_com_cos_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "c4p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_c4p_cos_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "pc4pn":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_pc4pn_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_p_cos_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "o3p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_o3p_ln_best_weights.pth", mapping_style = mode, device=device)
    elif mode == "c3p":
        model_all2martini = cg2martini_inference("weights/model_fm_rand_c3p_cos_best_weights.pth", mapping_style = mode, device=device)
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
    '''
    import time
    time_start = time.time()
    filename = get_absolute_file_paths_listdir("../aa2martini/martini_model/")
    #
    for i in filename:
        try:
            new_filename = i.split("/")[-1]
            print(new_filename)
            run_backmappng(
                {
                    "input": i,
                    "output": "riboback_martini_runtime/" + new_filename,
                    "mode": "martini",
                    "min": False
                }
            )
        except:
            print(traceback.format_exc())
            input()
    time_end = time.time()
    print(time_end - time_start)
    '''
    '''
    run_backmapping(
        {
            "input": "../aa2martini/com_model_mixture/",
            "output": "riboback_com_mixture_cos/",
            "mode": "com",
            "min": False,
            "device": "cpu"
        }
    )

    run_backmapping(
        {
            "input": "../aa2martini/p_model_mixture/",
            "output": "riboback_p_mixture_cos/",
            "mode": "p",
            "min": False,
            "device": "cpu"
        }
    )

    run_backmapping(
        {
            "input": "../aa2martini/pc4pn_model_mixture/",
            "output": "./riboback_pc4pn_mixture/",
            "mode": "pc4pn",
            "min": False,
            "device": "cpu"
        }
    )
    
    run_backmapping(
        {
            "input": "../aa2martini/c3p_model_mixture/",
            "output": "./riboback_c3p_mixture_cos/",
            "mode": "c3p",
            "min": False,
            "device": "cpu"
        }
    )

    run_backmapping(
        {
            "input": "../aa2martini/c4p_model_mixture/",
            "output": "./riboback_c4p_mixture_cos/",
            "mode": "c4p",
            "min": False,
            "device": "cpu"
        }
    )
    '''
    run_backmapping(
        {
            "input": "../aa2martini/martini_model_mixture/",
            "output": "./runtime/",
            "mode": "martini",
            "min": False,
            "device": "cpu"
        }
    )
    '''
    from pathlib import Path
    dataset1 = get_absolute_file_paths_listdir('../Arena/arena_pc4pn_mixture/')
    for i in dataset1:
        filename = i.split("/")[-1]
        file_path = Path(f"./riboback_pc4pn_mixture/{filename}")

        if file_path.exists():
            pass
        else:    
            print(i)
            ValueError        
    '''

    
