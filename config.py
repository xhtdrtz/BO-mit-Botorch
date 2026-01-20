# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 09:37:00 2026

@author: poettjt9
"""



from pathlib import Path  # darf drin bleiben, stört load_config nicht

DATA_PATH  = "C:\\Users\\poettjt9\\Desktop\\Python\\Excel\\cleaned_data.xlsx"
SHEET_NAME = "Sheet"
OUTPUT_DIR = "C:\\Users\\poettjt9\\Desktop\\Python\\Auswertung\\test1222"

# ✨ NEU: Fixierter Parameter für Optimum-Suche
FIXED_PARAMETER = "Concentration Mediator"           # Welcher Parameter soll fixiert sein?
FIXED_PARAMETER_VALUE = 10     # Bei welchem Wert?



# optional, für direkte Importe in anderen Skripten:
output_dir = Path(OUTPUT_DIR)
