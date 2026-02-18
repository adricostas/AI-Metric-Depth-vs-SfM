import numpy as np
import cv2
import pandas as pd
from pathlib import Path

def evaluate_depth(pred_metric, gt_metric):
    """
    Compare estimated depthmap against COLMAP data using scale-invariant metrics.
    """
    mask = (gt_metric > 0) & (np.isfinite(gt_metric))
    if np.sum(mask) < 10:
        return {"rmse": 0, "nrmse": 0, "abs_rel": 0, "corr": 0}

    pred = pred_metric[mask]
    gt = gt_metric[mask]

    # 1. RMSE Tradicional (en unidades arbitrarias)
    rmse = np.sqrt(np.mean((gt - pred) ** 2))
    
    # 2. nRMSE (Normalizado por el rango de la escena) - NUEVO
    # Esto nos dice el % de error respecto al tamaño del objeto
    depth_range = np.max(gt) - np.min(gt)
    n_rmse = (rmse / depth_range) * 100 if depth_range > 0 else 0
    
    # 3. Coeficiente de Correlación de Pearson - NUEVO
    # Mide la fidelidad estructural (independiente de la escala)
    correlation = np.corrcoef(pred, gt)[0, 1]
    
    # 4. AbsRel (Error Relativo Absoluto)
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    
    return {
        "Image": "", # Se rellena fuera
        "Corr (r)": correlation,
        "nRMSE (%)": n_rmse,
        "AbsRel": abs_rel,
        "RMSE (Units)": rmse
    }

def generate_full_report():
    output_dir = Path("data/output")
    colmap_dir = output_dir / "depthmaps"
    metric_dir = output_dir / "metric_depth"
    report_path = output_dir / "benchmarking_report.md"
    
    colmap_files = list(colmap_dir.glob("*.npy"))
    if not colmap_files:
        print(f"[ERROR] No se encontraron archivos en {colmap_dir}")
        return

    results = []

    for gt_file in colmap_files:
        img_name = gt_file.name 
        ai_file = metric_dir / img_name
        
        if not ai_file.exists():
            continue

        try:
            gt_depth = np.load(gt_file)
            ai_depth = np.load(ai_file)
            
            metrics = evaluate_depth(ai_depth, gt_depth)
            metrics['Image'] = img_name.replace(".npy", "")
            results.append(metrics)
        except Exception as e:
            continue

    if not results:
        print("[ERROR] No hay resultados para generar el reporte.")
        return

    df = pd.DataFrame(results)
    # Reordenar columnas para que 'Image' sea la primera
    cols = ['Image', 'Corr (r)', 'nRMSE (%)', 'AbsRel', 'RMSE (Units)']
    df = df[cols]
    
    with open(report_path, "w") as f:
        f.write("# 📊 Benchmarking: SfM Geometry vs AI Monocular Depth\n\n")
        f.write("This report quantifies the structural fidelity of the AI model. ")
        f.write("Since units are arbitrary, focus on **Correlation** and **nRMSE**.\n\n")
        
        f.write("## Per-Frame Metrics\n")
        f.write(df.to_markdown(index=False))
        
        f.write("\n\n## Global Average Summary\n")
        summary = df.mean(numeric_only=True).to_frame().T
        f.write(summary.to_markdown(index=False))
        
        # Añadir una pequeña guía de interpretación
        f.write("\n\n### Interpretation Guide\n")
        f.write("* **Correlation (r) > 0.90**: Excellent structural alignment.\n")
        f.write("* **nRMSE (%) < 10%**: AI depth fits the metric baseline with high precision.\n")
        f.write("* **AbsRel**: Measures depth consistency relative to the distance from camera.\n")

    print(f"[SUCCESS] Report generated at {report_path}")

if __name__ == "__main__":
    generate_full_report()