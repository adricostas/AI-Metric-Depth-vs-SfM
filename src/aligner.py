import numpy as np

class DepthAligner:
   # En src/aligner.py o DepthAligner
    import numpy as np

class DepthAligner:
   import numpy as np

class DepthAligner:
    @staticmethod
    def align(depth_ai, depth_colmap, p_low=10, p_high=90):
       # 1. Crear máscara de puntos donde COLMAP tiene datos válidos
        mask = (depth_colmap > 0) & (np.isfinite(depth_colmap))
        
        if np.sum(mask) < 100:
            return depth_ai # No hay suficientes puntos para una estadística fiable

        # 2. Extraer los valores coincidentes
        ai_values = depth_ai[mask]
        colmap_values = depth_colmap[mask]

        # 3. Calcular percentiles en ambos conjuntos
        ai_low, ai_high = np.percentile(ai_values, [p_low, p_high])
        colmap_low, colmap_high = np.percentile(colmap_values, [p_low, p_high])

        # 4. Calcular escala (s) y desplazamiento (t)
        # Queremos que: colmap = s * ai + t
        # Usamos la diferencia entre percentiles para la escala
        scale = (colmap_high - colmap_low) / (ai_high - ai_low + 1e-8)
        shift = colmap_low - (scale * ai_low)

        # 5. Ajustar el mapa completo de la IA
        depth_aligned = (depth_ai * scale) + shift
        
        # Limpieza de seguridad: evitar valores negativos o absurdos
        depth_aligned = np.maximum(depth_aligned, 1e-3)
        
        return depth_aligned, scale, shift