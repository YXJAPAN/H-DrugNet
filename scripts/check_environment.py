import os
"""Read-only runtime and data checks before launching submitted jobs."""
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import scipy.io
import torch

ROOT=Path(__file__).resolve().parents[1]
modules=['torch','torch_geometric','numpy','scipy','pandas','sklearn','rdkit','matplotlib','pypdf','pytest','pymupdf']
versions={name:getattr(importlib.import_module(name),'__version__','unknown') for name in modules}
legacy=Path(os.environ.get('HDRUGNET_DATA_ROOT', str(ROOT/'datasets')))
raw=scipy.io.loadmat(legacy/'data/raw_frequency_750.mat')['R']
assert raw.shape==(750,994) and set(np.unique(raw))==set(range(6))
assert torch.cuda.is_available(),'CUDA unavailable'
print(json.dumps({'python':sys.version,'versions':versions,'visible_gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  'free_total_gpu_bytes':[torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())],
                  'dataset_shape':list(raw.shape)},indent=2))
