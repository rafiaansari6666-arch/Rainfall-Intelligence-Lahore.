# Rainfall Intelligence – Lahore

**AI-Powered Rainfall Analysis, GIS Mapping and Prediction System**

## Overview

`Rainfall Intelligence – Lahore` is a local Streamlit scientific web application that automatically reads and analyzes historical meteorological station rainfall datasets (2015–2025) from a configured local folder on Windows.

## Quick Start (Windows)

1. Open a terminal in `Rainfall_Intelligence_Lahore`.
2. Ensure dependencies are installed:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the application:
   ```powershell
   streamlit run app.py
   ```

## Configuration

Edit `DATA_FOLDER` in `config.py` if your rainfall `.xls`, `.xlsx`, or `.csv` files are stored in a different directory. Original files are never modified.
