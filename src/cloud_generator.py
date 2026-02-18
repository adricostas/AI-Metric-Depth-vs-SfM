import numpy as np
import open3d as o3d
import cv2
from pathlib import Path

class CloudGenerator:
    def __init__(self, intrinsic_matrix):
        self.K = intrinsic_matrix
        self.fx, self.fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
        self.cx, self.cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]

    def generate(self, rgb, depth, w2c_matrix=None):
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        mask = (depth > 0) & (np.isfinite(depth))
        z = depth[mask]
        u = u[mask].flatten()
        v = v[mask].flatten()
        
        # Proyección a espacio de cámara (Local)
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        points = np.stack((x, y, z), axis=-1)
        
        # Colores (BGR a RGB)
        colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)[mask] / 255.0
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        # Si tenemos la pose de la cámara, transformamos la nube al espacio global (COLMAP)
        if w2c_matrix is not None:
            # Necesitamos la matriz Camera-to-World (inversa de W2C)
            if w2c_matrix.shape == (3, 4):
                temp = np.eye(4)
                temp[:3, :4] = w2c_matrix
                w2c_matrix = temp
            
            c2w = np.linalg.inv(w2c_matrix)
            pcd.transform(c2w)
            
        return pcd

# --- Para comparar en el script principal o main ---
def visual_debug_alignment(pcd_ai, pcd_colmap_sparse):
    """
    Visualiza la nube densa (IA) en color y la sparse (COLMAP) en rojo para contraste.
    """
    # Pintamos la sparse de COLMAP de rojo para que destaque
    pcd_colmap_sparse.paint_uniform_color([1, 0, 0])
    
    print("[INFO] Visualizing alignment: Dense AI (RGB) vs Sparse COLMAP (Red)")
    o3d.visualization.draw_geometries([pcd_ai, pcd_colmap_sparse], 
                                      window_name="Alignment Verification")

# --- Script de ejecución rápida ---
if __name__ == "__main__":
    # 1. Load frame and its estimated depthmap already scaled
    img = cv2.imread("data/frames/frame_048.jpg")
    depth = np.load("data/output/metric_depth/frame_048.jpg.npy")
    
    # 2.Define intrinsics 
    h, w = img.shape[:2]
    f = max(h, w) * 0.8 # Focal aproximada
    K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])

    gen = CloudGenerator(K)
    pcd = gen.generate(img, depth)
    
    print("[INFO] Showing point cloud...")
    o3d.visualization.draw_geometries([pcd])
    
    # 3. Save pointcloud
    o3d.io.write_point_cloud("data/output/reconstruction_frame_048.ply", pcd)