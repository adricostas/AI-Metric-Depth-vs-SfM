import pycolmap
import os
import cv2
from pathlib import Path
import open3d as o3d
import numpy as np

class ColmapEngine:
    """
    Class to handle the 3D reconstruction pipeline using PyCOLMAP.
    """
    def __init__(self, img_dir, output_dir):
        self.img_dir = Path(img_dir)
        self.output_dir = Path(output_dir)
        self.database_path = self.output_dir / "database.db"
        self.reconstruction = None
        
        # Ensure output directory exists
        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True)
    

    def import_colmap_model(self, model_dir):
        """
        Load a COLMAP model (BIN or TXT) and rebuild the reconstruction objects.
        """
        model_dir = Path(model_dir)
        if not model_dir.exists():
            print(f"[ERROR] Model directory {model_dir} does not exist.")
            return

        try:
            self.reconstruction = pycolmap.Reconstruction(model_dir)
            print(f"[INFO] Model imported from {model_dir}")
            print(f"[INFO] Points3D: {len(self.reconstruction.points3D)}, Images: {len(self.reconstruction.images)}")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")

    def run(self):
        """
        Executes the full SfM pipeline: Feature Extraction, Matching, and Mapping.
        """
        # 1. Feature Extraction (using SIFT)
        print("[INFO] Extracting features...")
        pycolmap.extract_features(self.database_path, self.img_dir, camera_model="SIMPLE_RADIAL")
        
        # 2. Feature Matching 
        # Sequential matching is enough for this case sin we have sequential images
        pairing_options = pycolmap.SequentialPairingOptions()
        pairing_options.overlap = 5
        pairing_options.loop_detection = True 

        pycolmap.match_sequential(
            database_path=self.database_path,
            pairing_options=pairing_options
        )

        # 3. Incremental Mapping
        print("[INFO] Starting incremental reconstruction...")
        reconstructions = pycolmap.incremental_mapping(
            self.database_path, 
            self.img_dir, 
            self.output_dir
        )        

        if not reconstructions:
            print("[ERROR] SfM failed to produce a reconstruction.")
            return None

        # Select the most complete reconstruction (usually the first one)
        self.reconstruction = reconstructions[0]
        print(f"[SUCCESS] Reconstruction finished with {len(self.reconstruction.points3D)} points.")
        return self.reconstruction

    def export_to_open3d(self):
        """
        Converts PyCOLMAP data structures to Open3D format for visualization and transformation.
        """
        if not self.reconstruction:
            print("[ERROR] No reconstruction available to export.")
            return None

        points_3d = []
        colors_3d = []

        # Iterate through the 3D points in the reconstruction
        for _, point3D in self.reconstruction.points3D.items():
            points_3d.append(point3D.xyz)
            colors_3d.append(point3D.color / 255.0)

        # Create Open3D PointCloud object
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(points_3d))
        pcd.colors = o3d.utility.Vector3dVector(np.array(colors_3d))
        
        return pcd

    def export_depthmaps(self):
        """
        Generates sparse depthmaps from the reconstruction by projecting 3D points
        back to the image planes.
        """
        if not self.reconstruction:
            print("[ERROR] No reconstruction available.")
            return

        output_dir = self.output_dir / "depthmaps"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        points3D = self.reconstruction.points3D
        
        for image_id, image in self.reconstruction.images.items():
            camera = self.reconstruction.cameras[image.camera_id]
            width, height = camera.width, camera.height
            depthmap = np.zeros((height, width), dtype=np.float32)
            
    
            w2c = image.cam_from_world() 
            R = w2c.rotation.matrix()
            t = w2c.translation
 
            count = 0
            for p2d in image.points2D:
                if not p2d.has_point3D():
                    continue
                
                p3d_id = p2d.point3D_id
                if p3d_id not in points3D:
                    continue

                p3d = points3D[p3d_id]
                xyz_cam = R @ p3d.xyz + t
                depth = xyz_cam[2]
                
                if depth <= 0: continue
                
                u, v = int(round(p2d.xy[0])), int(round(p2d.xy[1]))
                if 0 <= u < width and 0 <= v < height:
                    if depthmap[v, u] == 0 or depth < depthmap[v, u]:
                        depthmap[v, u] = depth
                        count += 1

         
            if count > 0:
               
                np.save(output_dir / f"{image.name}.npy", depthmap)
                
     
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                depth_vis = cv2.dilate(depthmap, kernel)
                
              
                valid_mask = depth_vis > 0
                if np.any(valid_mask):
                    d_min = np.min(depth_vis[valid_mask])
                    d_max = np.max(depth_vis[valid_mask])
                    
              
                    if d_max > d_min:
                        depth_norm = 255 * (depth_vis - d_min) / (d_max - d_min)
                    else:
                        depth_norm = depth_vis * 0 + 128 
                        
                    depth_norm[~valid_mask] = 0 
                    
                    depth_color = cv2.applyColorMap(depth_norm.astype(np.uint8), cv2.COLORMAP_MAGMA)
                    
                    cv2.imwrite(str(output_dir / f"{image.name}_vis.png"), depth_color)
                        
           