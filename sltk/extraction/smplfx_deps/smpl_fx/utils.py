import numpy as np
import torch
from smplx.utils import Tensor


# Added from Pixel3DMM
def load_eyelids(path: str, dtype=torch.float32) -> Tensor:
    blendshapes = torch.from_numpy(np.load(path)).to(dtype=dtype)[None]
    return blendshapes
