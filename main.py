import os
import sys
import cv2
import numpy as np
import open3d as o3d
from pathlib import Path
from src import (FrameExtractor, ColmapEngine, DepthAligner, DepthAIHandler, CloudGenerator, TSDFIntegrator)


def main():
    # --- Paths ---
    video_input = "data/input_video/carousel.mp4"
    frames_dir = Path("data/frames")
    output_dir = Path("data/output")
    model_dir = output_dir / "0" 
    metric_output_dir = output_dir / "metric_depth"

    # 1. Prepare SfM engine
    sfm_engine = ColmapEngine(img_dir=frames_dir, output_dir=output_dir)

    # 2. Reconstrucción SfM
    if model_dir.exists() and any(model_dir.iterdir()):
        sfm_engine.import_colmap_model(model_dir)
    else:
        if not frames_dir.exists() or not any(frames_dir.iterdir()):
            extractor = FrameExtractor(max_frames=1000, motion_threshold=50.0)
            frames = extractor.load_and_filter(video_input)
            extractor.save_for_colmap(frames_dir)
        sfm_engine.run() 
    
    if not sfm_engine.reconstruction:
        print("[ERROR] Reconstruction is not available.")
        return

    # 3. Inicializar AI Engine
    ai_engine = DepthAIHandler(model_type='vits')

    # 4. Exportación y Procesamiento (Si no existe)
    final_mesh = None
    if not any(metric_output_dir.glob("*.npy")):
        print("[INFO] Exporting and Aligning...")
        sfm_engine.export_depthmaps()
        metric_output_dir.mkdir(parents=True, exist_ok=True)

       # 1. Preparación inicial de la cámara (común para todos los frames)
        sample_image_id = list(sfm_engine.reconstruction.images.keys())[0]
        image_data_sample = sfm_engine.reconstruction.images[sample_image_id]
        cam = sfm_engine.reconstruction.cameras[image_data_sample.camera_id]

        # Inicializar integrador y generador con parámetros correctos
        integrator = TSDFIntegrator(cam.params, voxel_length=0.01, sdf_trunc=0.03)
        K = np.array([[cam.params[0], 0, cam.params[1]],
                    [0, cam.params[0], cam.params[2]],
                    [0, 0, 1]])
        cloud_gen = CloudGenerator(K)

        print("[INFO] Exportando, Alineando e Integrando en un único bucle...")
        # 2. Iteración directa sobre la reconstrucción de COLMAP
        for image_id, image_data in sfm_engine.reconstruction.images.items():
            img_name = image_data.name
            img_path = frames_dir / img_name
            npy_colmap_path = output_dir / "depthmaps" / f"{img_name}.npy"

            if not img_path.exists() or not npy_colmap_path.exists():
                print(f"[SKIP] Faltan archivos para {img_name}")
                continue

            # --- Procesamiento de Imagen y Depth ---
            img = cv2.imread(str(img_path))
            depth_ai = ai_engine.predict(img) 
            depth_colmap = np.load(npy_colmap_path)

            # Alineación a escala métrica/COLMAP
            final_metric_depth, scale, shift = DepthAligner.align(depth_ai, depth_colmap)
            
            # --- Pose (Extrínsecos) ---
            w2c_matrix = image_data.cam_from_world().matrix()
            if w2c_matrix.shape == (3, 4):
                temp = np.eye(4)
                temp[:3, :4] = w2c_matrix
                w2c_matrix = temp
            
            c2w = np.linalg.inv(w2c_matrix)

            # --- Exportación de depuración (opcional) ---
            # Guardar depth visual (Magma)
            depth_norm = cv2.normalize(depth_ai, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
            cv2.imwrite(f"data/output/estimatedDepth_{img_name}.png", depth_color)

            # Guardar nube de puntos individual (opcional)
            # pcd = cloud_gen.generate(img, depth_ai, w2c_matrix=None)
            # o3d.io.write_point_cloud(f"data/output/reconstruction_{img_name}.ply", pcd)
            
            # Guardar el .npy métrico
            metric_output_dir.mkdir(parents=True, exist_ok=True)
            np.save(metric_output_dir / f"{img_name}.npy", final_metric_depth)

           # --- Integración TSDF ---
            # Calculamos el corte dinámico basado en los puntos reales de COLMAP
            dynamic_max = np.percentile(depth_colmap[depth_colmap > 0], 90)
            
            print(f"[FUSION] Integrando {img_name} | Max Depth: {dynamic_max:.2f}")
            integrator.add_frame(img, final_metric_depth, c2w, max_depth=50)
        
        # 6. Generar y mostrar resultado
        final_mesh = integrator.get_mesh()
   



        # 3. Extraer TODA la reconstrucción Sparse de COLMAP
        print("[INFO] Extrayendo todos los puntos 3D de la reconstrucción...")
        all_points_3d = []
        all_colors_3d = []

        for point_id, point_obj in sfm_engine.reconstruction.points3D.items():
            all_points_3d.append(point_obj.xyz)
            #all_colors_3d.append(point_obj.color / 255.0)
            all_colors_3d.append([0, 1, 0])

        pcd_full_sparse = o3d.geometry.PointCloud()
        pcd_full_sparse.points = o3d.utility.Vector3dVector(np.array(all_points_3d))
        pcd_full_sparse.colors = o3d.utility.Vector3dVector(np.array(all_colors_3d))


        # o3d.visualization.draw_geometries( [pcd_full_sparse, final_mesh], 
        #                                 window_name="Densa (IA) + Reconstrucción Completa (COLMAP)")
        o3d.visualization.draw_geometries( [final_mesh], 
                                        window_name="Densa (IA) + Reconstrucción Completa (COLMAP)")
   
if __name__ == "__main__":
    main()