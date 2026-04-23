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

# git pde-jepa: 

# Keep Meta's original Scaffold router!
from app.scaffold import main as app_main

parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, help="name of config file to load", default="configs.yaml")
parser.add_argument(
    "--gpu",
    type=str,
    default="cuda:0",
    help="Which device to use on local machine (e.g., cuda:0)",
)

def process_main(fname, gpu):
    # 1. Isolate the environment to the single requested GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu.split(":")[-1])

    from src.utils.logging import get_logger

    logger = get_logger(force=True)
    logger.setLevel(logging.INFO)

    logger.info(f"called-params {fname}")

    # 2. Load config
    params = None
    with open(fname, "r") as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
        logger.info("loaded params...")

    # 3. Log config and save a backup to the folder
    pprint.PrettyPrinter(indent=4).pprint(params)
    folder = params.get("folder", "./logs")
    params_path = os.path.join(folder, "params-pretrain.yaml")
    
    folder_path = Path(folder)
    folder_path.mkdir(parents=True, exist_ok=True)
    
    with open(params_path, "w") as f:
        yaml.dump(params, f)

    # Note: Removed init_distributed() here since we are on a single GPU
    logger.info(f"Running Single-GPU Training on {gpu}...")

    # 4. Launch the app through the scaffold!
    # Because your YAML says `app: vjepa_2_1`, scaffold will dynamically 
    # route this to `app.vjepa_2_1.train_jepa.main(args=params)`
    app_main(params["app"], args=params)

if __name__ == "__main__":
    args = parser.parse_args()
    
    process_main(fname=args.fname, gpu=args.gpu)

    # # cd vjepa2
    # python -m app.main_pde --fname /home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml / train_pde_64px_V1e-5_T20.yaml