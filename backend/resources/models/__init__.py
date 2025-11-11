# Copyright (c) CAIRI AI Lab. All rights reserved

from .convlstm_model import ConvLSTM_Model
from .e3dlstm_model import E3DLSTM_Model
from .phydnet_model import PhyDNet_Model
from .simvp_model import SimVP_Model

model_maps = {
    'convlstm': ConvLSTM_Model,
    'e3dlstm': E3DLSTM_Model,
    'phydnet': PhyDNet_Model,
    'simvp': SimVP_Model,
}

__all__ = [
    'ConvLSTM_Model', 'E3DLSTM_Model',  'PhyDNet_Model','SimVP_Model',
]