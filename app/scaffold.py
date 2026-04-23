# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def main(app, args, resume_preempt=False):

    logger.info(f"Running pre-training of app: {app}")
    return importlib.import_module(f"app.{app}.train_pde_jepa_phase1").main(args=args, resume_preempt=resume_preempt) # train_jepa, train_jepa_decoder, train_pde_jepa_phase1, train_pde_jepa_phase2, etc. are all routed through this scaffold. The app key in the YAML determines which one is called.
