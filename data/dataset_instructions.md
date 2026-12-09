# PlantVillage Dataset Download & Preparation Instructions

## 1. Source & Legal Usage Conditions
- **Dataset:** PlantVillage Dataset
- **Authors:** Sharada P. Mohanty, David P. Hughes, Marcel Salathe (2016)
- **GitHub Source:** https://github.com/spMohanty/PlantVillage-Dataset
- **License:** CC0 1.0 Universal (Public Domain Dedication) — legally accessible for academic, research, and open-source portfolio projects.

## 2. Option A: Download via Git (Recommended)
From your project root in PowerShell:
```powershell
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git temp_pv
mkdir data\raw
Move-Item temp_pv\raw\color data\raw\color
Remove-Item -Recurse -Force temp_pv
```

## 3. Option B: Download via Kaggle / Direct ZIP
1. Download the PlantVillage dataset ZIP containing the `color` directory (38 class folders).
2. Extract the 38 class folders into `PlantCare-AI/data/raw/color/`.

## 4. Verify Folder Structure
Run a quick check in PowerShell:
```powershell
(Get-ChildItem data\raw\color -Directory).Count
```
Expected output: `38`

## 5. Hardware-Friendly CPU Subset Option
If you are training on a Windows laptop without a dedicated NVIDIA GPU, use the built-in `--cpu-fast` flag:
```powershell
python -m src.train --model both --cpu-fast
```
This preserves all 38 classes while sampling up to 150 unique images per class (`random_state=42`), running corruption checks, SHA-256 deduplication, and 70/15/15 stratified splitting automatically.
