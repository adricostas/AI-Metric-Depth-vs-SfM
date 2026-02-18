import open3d as o3d
import numpy as np
import cv2

class TSDFIntegrator:
    def __init__(self, camera_params, voxel_length=0.01, sdf_trunc=0.03):
        """
        camera_params: [f, cx, cy, k] de COLMAP (SIMPLE_RADIAL)
        voxel_length: Tamaño del voxel (unidades COLMAP).
        sdf_trunc: Distancia de truncamiento (recomiendo 3x voxel_length).
        """
        self.f, self.cx, self.cy, self.k = camera_params
        
        # Dimensiones para iPhone/Vertical (Ajustar si tu vídeo es horizontal)
        self.width = 720
        self.height = 1280
        
        # 1. Definir el volumen TSDF
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )
        
        # 2. Configurar Intrínsecos (Orden: width, height, fx, fy, cx, cy)
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.f, self.f, self.cx, self.cy
        )

    def add_frame(self, img_rgb, depth_map, c2w_matrix, max_depth=5.0):
        """
        Integra un frame. Los puntos con profundidad > max_depth se ignoran.
        """
        # Asegurar formato para Open3D
        color_o3d = o3d.geometry.Image(cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB))
        depth_o3d = o3d.geometry.Image(depth_map.astype(np.float32))
        
        # Crear RGBD
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, 
            depth_o3d,
            depth_scale=1.0, 
            depth_trunc=max_depth, # <--- Recorte de fondo aplicado aquí
            convert_rgb_to_intensity=False
        )
        
        # Invertir c2w para obtener world-to-camera (w2c)
        w2c = np.linalg.inv(c2w_matrix)
        
        # Integración volumétrica
        self.volume.integrate(rgbd, self.intrinsic, w2c)

    def get_mesh(self):
        """Extrae la malla promediada final."""
        mesh = self.volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        return mesh
    def get_cloud(self):
        """Extracts the final fused point cloud."""
        return self.volume.extract_point_cloud()