<p align="center">
  <h1 align="center">🩺 SMART PHYSIOTHERAPIST</h1>
  <p align="center">
    <strong>Radar-Based Gesture Recognition Pipeline for Edge AI</strong>
  </p>
</p>

## 📝 Overview

**SMART PHYSIOTHERAPIST** is a TinyML project focused on developing a lightweight AI model to assist individuals during physical rehabilitation. Envisioning a future where Artificial Intelligence is seamlessly integrated into daily life, this application uses 60 GHz Frequency-Modulated Continuous Wave (FMCW) radars to evaluate movement quality and provide corrective feedback in a non-intrusive, privacy-preserving manner.

The project evaluates data from **SR250Mate** and **Infineon** radar sensors, processing raw `.npy` radar data from multi-antenna configurations to generate time-distance heatmaps. Ultimately, the system is designed and optimized for deployment on resource-constrained edge hardware, specifically the **Arduino Nano 33 BLE Sense**, using Edge Impulse.

**Authors:** Moein Taherinezhad, Dorsa Motiallah, Amirali Askari  
**Course:** Edge AI, Politecnico di Milano

---

## 🚀 Features

- **Hardware Agnostic Data Pipeline**: Unified processing outputs regardless of whether data was sourced from SR250Mate or Infineon radars.
- **TinyML Deployment**: End-to-end model development and deployment tailored for the Arduino Nano 33 BLE Sense via Edge Impulse and the EON Compiler.
- **5-Class Gesture Recognition**: Classifies distinct body configurations including: Left Arm Up, Left Leg Up, Right Arm Up, Right Leg Up, and Still Position.
- **Advanced Decluttering**: Implements an Exponential Moving Average (EMA) algorithm for dynamic background subtraction.
- **Multichannel Fusion**: Horizontally stacks data across 3 separate rx antennas (`rx0`, `rx1`, `rx2`) taking advantage of complementary viewing angles. 

---
- **Automated Clipping**: Utilizes Tukey's robust outlier metrics to mathematically detect and discard initial sensor "startup spikes."
- **FFT Transformation Pipeline**: Maps Infineon raw ADC counts to standardized range profiles using Blackman-Harris windowing.
- **Dataset Splitting**: Includes a built-in automated train/test splitting module preserving label-based class distribution.

---

## 🧠 Preprocessing Pipeline

The primary notebook (`Preprocessing.ipynb`) transforms 3D raw time-series radar frames into cleanly segmented 2D image structures (`.png`) that are heavily optimized for Edge AI CNN architectures. 

### Data Operations:
1. **Startup Spike Removal**: Detects amplitude noise at hardware boot leveraging IQR tracking and removes unrepresentative frames.
2. **Transform & Windowing**: Applies normalisation logic (`-1` to `+1`) and computes Range FFTs, mitigating spectral leakage with a Blackman-Harris window (Infineon-specific).
3. **Chirp Averaging**: Averages multidimensional chirp profiles into concise one-dimensional frame arrays.
4. **Declutter EMA**: Computes real-time dynamic background normalization to remove static hardware crosstalk or stationary environment clutter.
5. **Crop & Multi-Antenna Concatenation**: Keeps only the most informative range bins (45 for SR250Mate, 60 for Infineon) and automatically stitches the cleaned arrays from `rx0`, `rx1`, and `rx2` across unified timestamp domains. This allows the model to learn spatial relationships from 3 distinct viewpoints.
6. **2D Heatmap Render**: Normalizes the final matrix mapping it to an 8-bit `uint8` Image format for lightweight, rapid dataset extraction targeting Convolutional Neural Networks (CNNs).

---

## 🤖 Model Training & Edge Deployment

The deep learning workflow leverages **Edge Impulse**:
1. Converted 2D heatmaps (from 5-second observation windows) are uploaded to Edge Impulse.
2. Models (Custom CNNs, MobileNet variants) are trained using quantized parameters to accommodate the Arduino Nano 33 BLE constraints (< 256 kB RAM, < 1 MB Flash). 
3. After evaluating both sensors, the **SR250Mate** data paired with a custom CNN achieved high accuracy (up to 96%) while staying well within the memory footprint of the board, offering a more practically and economically viable solution for Edge deployment than the Infineon models. 

---

## 📂 Project Structure

```
SMART_PHYSIOTHERAPIST/
│
├── Preprocessing.ipynb            # Core pipeline mapping Raw RF → Image Heatmaps
├── readme.txt                     # Dataset format indicator notes
├── raw datasets.zip               # Raw .npy radar captures across rx channels
├── preprocessed_image_datasets.zip# Packaged outputs mapped with label formatting
└── Report.pdf                     # Comprehensive Edge AI project report
```

---

## 🔧 Installation & Usage

1. **Prerequisites**
   Ensure you have a working Python environment with the following packages installed:
   ```bash
   pip install numpy pandas matplotlib scipy Pillow
   ```

2. **Run the Preprocessing Notebook**
   Open `Preprocessing.ipynb` using Jupyter Notebook, JupyterLab, or VS Code. Ensure that the `INPUT_DIR` and `OUTPUT_DIR` constant variables are mapping to the unzipped payload. 
   
3. **Execute Dataset Splitting**
   The final code block within the Notebook initiates a proportional randomized distribution array separating generated frames into respective `train` and `test` environments based on the given `SPLIT_RATIO`.

---

## 📊 Dataset Nomenclature

Labels are algorithmically embedded into the output visual structures. A typical generated heatmap dataset matches the form constraint: `[Gesture_Name].[Time_Stamp_Iteration].png`.

- Dataset `1` maps internally to our primary evaluated captures.
- Dataset `2` correlates cross-validation references to external Infineon captures.

---

> **Note:** The raw and preprocessed datasets (`.zip` files) are not included in this repository due to GitHub file size limits. 

<p align="center">
  <i>Developed for the Edge AI coursework – Politecnico di Milano.</i>
</p>