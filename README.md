# Empirical Analysis: Monocular AI Depth vs. Geometric SfM

This project provides a technical framework to evaluate the geometric accuracy of **Monocular Depth Estimation (MDE)** models against a **Structure-from-Motion (SfM)** baseline.

## 🎯 Project Overview

The core of this research is to investigate how modern Transformer-based depth models come to traditional geometric triangulation. We use **Depth-Anything-V2 (Metric for Indoor Spaces, ViT-S model)** as our primary estimator. 

> **Technical Note on Scale**: It is important to clarify that neither the AI nor the SfM (COLMAP) provide an absolute metric scale by default. Instead, we use the SfM sparse reconstruction as a **geometric Ground Truth** to audit the AI's structural fidelity and relative depth consistency.

## 🛠 Technical Pipeline

1.  **Baseline Generation**: A sparse 3D reconstruction is built using **COLMAP** to establish camera poses and a coordinate system.
2.  **Dense Estimation**: **Depth-Anything-V2-metric** generates high-density depth maps. This model is chosen for its efficiency and ability to handle indoor lighting and textures.
3.  **Cross-Modal Alignment (Percentile-Based)**: Instead of standard least-squares, we implement a **Percentile-Based Alignment**. This method matches the AI depth distribution to the SfM sparse points using specific percentile anchors, providing a more robust fit against outlier noise.
4.  **Volumetric Fusion (TSDF)**: Integrating multiple frames into a single 3D surface using a **Truncated Signed Distance Function (TSDF)**.

## 🧱 TSDF Integration & Noise Management

As shown in our empirical tests, monocular AI models face a significant challenge: **Background Depth Uncertainty**.

![Initial raw back-projection showing background noise](dense_reconstruction.png)  
*Figure 1: Initial raw back-projection. Notice the significant geometric noise and stretching in the background.*

### The Noise Problem
The AI is exceptionally good at identifying the structure of the **carousel** (the primary object), but it struggles with far-field estimation. In 3D space, this manifests as:
* **Geometric "Nebula"**: The background expands into a chaotic cloud of points because the AI lacks enough parallax information to define far distances accurately.
* **Stretching**: Objects at the edges of the frustum often appear elongated due to perspective distortion in the estimation.

### The TSDF Solution
To solve this, we implement **TSDF Fusion** with **Dynamic Clipping**:
* **Cleanup**: We use the 90th-95th percentile of the COLMAP sparse data to determine a `max_depth` limit for each frame.
* **The Result**: We prune the unreliable background noise, keeping only the high-fidelity reconstruction of the carousel. While the AI's background estimation is "broken," the central object remains geometrically sound and suitable for 3D modeling.

![Fused Carousel Mesh](dense_reconstruction_filtered.png)  
*Figure 2: Final TSDF mesh after dynamic clipping. The background noise is removed, leaving a solid, clean reconstruction of the carousel.*

## 📈 Evaluation Metrics (Scale-Invariant)

Since both SfM and Monocular AI models operate in arbitrary coordinate systems, absolute error values (like raw RMSE) are uninformative. This pipeline uses **Relative & Normalized Metrics** to objectively quantify geometric fidelity.

### Key Metrics Defined

* **Pearson Correlation ($r$)**: Our primary KPI. It measures the linear agreement between AI depth and SfM geometry. A high $r$ (e.g., > 0.85) proves the AI correctly identifies the relative 3D structure, regardless of scale.
* **nRMSE (Normalized RMSE %)**: The Root Mean Square Error divided by the scene's depth range ($D_{max} - D_{min}$). 
    * *Why:* It expresses the error as a percentage of the total volume. An nRMSE of 5% means the error is minimal relative to the object's size, allowing for a universal quality standard in unitless environments.
* **AbsRel (Absolute Relative Error)**: The average ratio of the error to the reference depth. It penalizes errors more heavily when they occur closer to the camera.

### Understanding the Values

| Metric | Range | Interpretation |
| :--- | :--- | :--- |
| **Corr (r)** | 0 to 1 | **> 0.80**: High structural agreement. The AI "sees" the same shapes as COLMAP. |
| **nRMSE (%)** | 0% to 100% | **< 10%**: Excellent volumetric fit. The dense surface closely follows the sparse anchors. |
| **AbsRel** | 0 to $\infty$ | **< 0.10**: Minimal relative depth bias. |



### 📊 Detailed Quality Report
For every reconstruction, the pipeline generates a comprehensive analysis. You can link or check the per-frame breakdown here:
* **[View Quality Report](data/output/benchmarking_report.md)**: Contains the $s$ (scale), $t$ (shift), and nRMSE for every processed frame to identify specific temporal drifts or alignment failures.

### 📊 Dense + Sparse Comparison

A critical feature of this pipeline is the ability to overlay the **Sparse "Ground Truth"** from COLMAP with the **Dense AI Mesh** to verify structural alignment.

![Dense vs Sparse Overlay](sparse_dense_comparison.png)  
*Figure 3: Combined view. Green points represent COLMAP's sparse geometric anchors, validating the AI's dense surface.*

## ⚙️ Installation & Usage

### 🛠 Setup Environment

1. **Clone this repository**:
   ```bash
   git clone [https://github.com/youruser/your-repo-name.git](https://github.com/youruser/your-repo-name.git)
   cd your-repo-name
   ```
2. **Clone the Depth-Anything-V2 repository**
    ```bash
    git clone [https://github.com/DepthAnything/Depth-Anything-V2.git](https://github.com/DepthAnything/Depth-Anything-V2.git)
    ````
3. **Install dependencies**
    ```bash
    pip install -r requirements.txt
    
### 📥 Model Weights
This project requires **Depth-Anything-V2 Small (ViT-S)** weights:

1. Create a `checkpoints` folder.
2. Download `depth_anything_v2_metric_hypersim_vits.pth` from the official repository.

### Quick Start
1. Place your input video into `/data/input_video` directory
2. Run the main orchestration script

    ```bash
    # Run the analysis (Ensure your video is in data/input_video/)
    python main.py

## 🏁 Conclusion: The Synergy of AI and Geometry

This project demonstrates that while Monocular AI Depth models (MDE) have reached a "near-photorealistic" level of detail, they are not yet a standalone replacement for classical geometric SfM in precision tasks. 

### Key Takeaways:
* **The "Hallucination" Factor**: AI models tend to "hallucinate" depth in low-texture areas or distant backgrounds where SfM simply fails to find points. While this creates a dense look, it introduces geometric noise that must be filtered using volumetric constraints (TSDF).
* **Relative vs. Absolute**: The experiment confirms that MDE is excellent at capturing **local geometry** (the shape of the carousel), but struggles with **global consistency** (the scale of the room).
* **Complementary Strengths**: The future of 3D reconstruction lies in this hybrid approach: using **SfM for the skeletal "truth"** (camera poses and anchor points) and **AI for the "skin"** (dense surfaces).

