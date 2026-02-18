import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" 
os.environ["OMP_NUM_THREADS"] = "1"         
os.environ["MKL_NUM_THREADS"] = "1"         
import cv2
cv2.setNumThreads(0) 
import torch
import sys
import numpy as np
from pathlib import Path
from PIL import Image

project_root = Path(__file__).resolve().parent.parent
lib_path = project_root / "Depth-Anything-V2/metric_depth"

if str(lib_path) not in sys.path:
    sys.path.append(str(lib_path))

from depth_anything_v2.dpt import DepthAnythingV2


class DepthAIHandler:
    def __init__(self, model_type='vitl'): # 'vits', 'vitb', 'vitl'
        self.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
                'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
            }
        self.model = DepthAnythingV2(**{**model_configs['vits'], 'max_depth': 10})
        self.model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_metric_hypersim_vits.pth'))
        self.model.to(self.device).eval()
        # model_configs = {
        #     'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        #     'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
        # }
        
        # self.model = DepthAnythingV2(**model_configs[model_type])
        # #self.model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{model_type}.pth', map_location='cpu'))
        # self.model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_metric_hypersim_vits.pth', map_location='cpu'))
        
        # self.model.to(self.device).eval()

    def predict(self, frame):
        """
        frame: numpy array (BGR desde OpenCV)
        """
        try:
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            with torch.no_grad():
                h, w = frame_rgb.shape[:2]
                # infer_image ya devuelve un mapa de profundidad "linealizado" según el modelo
                depth = self.model.infer_image(frame_rgb)
                resized_pred = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
   
            return resized_pred
        except Exception as e:
            print(f"[ERROR estimating depthmaps with DepthAnything] {e}")
            return None