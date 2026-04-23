# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os
import pprint
from pathlib import Path
import yaml
import logging

# 1. Bypass Scaffold and import your custom decoder loop directly!
# (Assuming train_decoder.py is saved in the app/ folder) decoder_main
from app.vjepa_2_1.train_pde_jepa_decoder import main_fno_based as decoder_main  # main_unet, main_pi_unet

parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, help="name of config file to load", default="configs.yaml")
parser.add_argument(
    "--gpu",
    type=str,
    default="cuda:0",
    help="Which device to use on local machine (e.g., cuda:0)",
)

def process_main(fname, gpu):
    # Isolate the environment to the single requested GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu.split(":")[-1])

    from src.utils.logging import get_logger

    logger = get_logger(force=True)
    logger.setLevel(logging.INFO)
    logger.info(f"called-params {fname}")

    # Load original config
    params = None
    with open(fname, "r") as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
        logger.info("loaded params...")

    # ---------------------------------------------------------
    # DYNAMIC CONFIG OVERRIDES (Keeping your YAML untouched!)
    # ---------------------------------------------------------
    # Force the output folder to a new directory
    params["folder"] = "./logs/decoder_run"
    
    # Extract the original sequence length from YAML (10 frames)
    original_frames = params["data"]["dataset_fpcs"][0]
    
    # Force the Dataloader to grab 2 EXTRA frames (10 context + 2 targets = 12 frames)
    params["data"]["dataset_fpcs"] = [original_frames + 2]
    # ---------------------------------------------------------

    # Log config and save a backup to the NEW folder
    pprint.PrettyPrinter(indent=4).pprint(params)
    folder = params.get("folder")
    params_path = os.path.join(folder, "params-decoder.yaml")
    
    folder_path = Path(folder)
    folder_path.mkdir(parents=True, exist_ok=True)
    
    with open(params_path, "w") as f:
        yaml.dump(params, f)

    logger.info(f"Running Single-GPU Decoder Training on {gpu}...")

    # 2. Launch the decoder! (No 'app' argument needed anymore)
    decoder_main(args=params)

if __name__ == "__main__":
    args = parser.parse_args()
    process_main(fname=args.fname, gpu=args.gpu)

    # cd vjepa2
    # python -m app.main_pde_decoder --fname /home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml