"""
Bayesian Optimization mit BoFire für 2-4 Faktoren
Automatische Erkennung, adaptive Parameter, interaktive Visualisierungen

🔧 CLEANED VERSION (ohne fixed_parameter_optimization)
✨ MIT 2D SURFACE PLOTS
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

# Visualization
from itertools import combinations
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tabulate import tabulate
import matplotlib.patches as mpatches

# Console / Utilities
from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)

from config import DATA_PATH, SHEET_NAME, OUTPUT_DIR, FIXED_PARAMETER, FIXED_PARAMETER_VALUE
data_path = str(DATA_PATH)  # ← Konvertiere zu String
sheet_name = SHEET_NAME



# ============================================
# BoTorch Backend
# ============================================
from botorch_pure import (
    setup_botorch_model,
    predict_botorch,
    get_botorch_candidates,
)
print("✓ BoTorch Backend geladen")


# ================= USER SETTINGS =================
verbose_default = True
# =================================================



# ============================================================================
# UTILITIES
# ============================================================================

def load_config(config_path='config.py'):
    """Laden der Konfiguration aus Python-Datei."""
    config = {}
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if '=' in line and not line.startswith('#'):
                key, val = line.split('=', 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                config[key] = val
    return config

def load_data(path, sheet_name=None):
    """Laden der Excel-Datei mit Messdaten."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_excel(path, sheet_name=sheet_name) if sheet_name else pd.read_excel(path)
    df.columns = df.columns.str.strip()
    return df

# ============================================================================
# BOTORCH WRAPPER FUNCTIONS
# ============================================================================

def setup_botorch_strategy(factor_cols, bounds, data_df, target_col, maximize=True):
    """Wrapper um setup_botorch_model (liefert model_dict, domain=None)."""
    model_dict = setup_botorch_model(
        factor_cols=factor_cols,
        bounds=bounds,
        data_df=data_df,
        target_col=target_col,
        maximize=maximize,
        device='cpu',
    )
    return model_dict, None  # domain wird im Skript nicht mehr genutzt

def predict_botorch_wrapper(strategy, X_raw, factor_cols, bounds, x_scaler=None):
    """Wrapper um predict_botorch aus botorch_pure."""
    # strategy ist hier das model_dict
    from botorch_pure import predict_botorch
    return predict_botorch(strategy, X_raw)

def get_botorch_candidates_wrapper(strategy, factor_cols, bounds, n_candidates=3):
    """Wrapper um get_botorch_candidates aus botorch_pure."""
    # strategy ist hier das model_dict
    from botorch_pure import get_botorch_candidates
    return get_botorch_candidates(model_dict=strategy, n_candidates=n_candidates)



    
    
# ============================================================================
# OPTIMUM-SUCHE UNTER NEBENBEDINGUNG (Fixed Parameters)
# ============================================================================

def get_best_point_with_fixed_param_measured(df, factor_cols, target_col,
                                              fixed_col, fixed_val, tol=1e-6):
    """
    Gibt den BESTEN GEMESSENEN Punkt bei fixiertem Parameterwert zurück.
    
    Args:
        df: Trainings-DataFrame
        factor_cols: Liste aller Faktoren
        target_col: Zielvariable (z.B. 'AQY')
        fixed_col: Parameter, der fixiert sein soll (z.B. 'pH')
        fixed_val: Wert des fixierten Parameters (z.B. 2.23)
        tol: Toleranz für Floating-Point Vergleich
    
    Returns:
        pd.Series mit bester Zeile oder None
    """
    mask = np.isclose(df[fixed_col].values, fixed_val, atol=tol)
    df_fixed = df.loc[mask].reset_index(drop=True)
    
    if df_fixed.empty:
        return None
    
    best_idx = df_fixed[target_col].idxmax()
    return df_fixed.loc[best_idx]


def find_model_optimum_with_fixed_param(strategy, factor_cols, bounds, df,
                                        target_col, fixed_col, fixed_val,
                                        N_grid=None):
    """
    Findet das BoFire-MODELLBASIERTE OPTIMUM unter Nebenbedingung.
    
    Nutzt eine feine Grid-Search über die freien Faktoren,
    bei festem Wert eines Parameters. Wertet BoFire-Vorhersagen aus.
    
    Args:
        strategy: Trainiertes BoFire-Strategy-Objekt
        factor_cols: Liste aller Faktoren (z.B. ['Pt', 'Rh', 'Cat', 'pH'])
        bounds: Bounds aller Faktoren
        df: Trainings-DataFrame (für Faktor-Infos)
        target_col: Zielvariable
        fixed_col: Parameter der fixiert sein soll (z.B. 'pH')
        fixed_val: Wert des fixierten Parameters
        N_grid: Auflösung des Gitters pro Dimension (default=30)
    
    Returns:
        dict mit Optimum-Info: {
            'factor_values': {col: val, ...},
            'predicted_target': float,
            'predicted_sigma': float,
            'grid_size': int
        }
    """
    
    # Finde Index des fixierten Parameters
    if fixed_col not in factor_cols:
        print(Fore.RED + f"❌ Parameter '{fixed_col}' nicht in {factor_cols}")
        return None
    
    fixed_idx = factor_cols.index(fixed_col)
    free_indices = [i for i in range(len(factor_cols)) if i != fixed_idx]
    free_cols = [factor_cols[i] for i in free_indices]
    free_bounds = [bounds[i] for i in free_indices]
    
    # sinnvolle Defaults nach Dimensionalität
    if N_grid is None:
        if len(free_cols) == 1:
            N_grid = 200   # 200 Punkte entlang der Achse
        elif len(free_cols) == 2:
            N_grid = 80    # 80x80 = 6 400
        elif len(free_cols) == 3:
            N_grid = 35    # 35^3 ≈ 42 875
        else:
            N_grid = 20    # Fallback
    
    print(Fore.CYAN + f"\n🔍 Suche BoFire-Optimum mit {fixed_col} = {fixed_val}")
    print(Fore.YELLOW + f"   Freie Parameter: {free_cols}")
    print(Fore.YELLOW + f"   Gitter-Auflösung: {N_grid} pro Dimension")
    
    # Baue Gitter über freie Dimensionen
    grids = [np.linspace(free_bounds[i][0], free_bounds[i][1], N_grid) 
             for i in range(len(free_cols))]
    
    # Meshgrid (für 2 oder 3 freie Faktoren)
    if len(free_cols) == 1:
        GRID = np.array([grids[0]]).T  # (N_grid, 1)
    elif len(free_cols) == 2:
        G1, G2 = np.meshgrid(grids[0], grids[1], indexing='ij')
        GRID = np.c_[G1.ravel(), G2.ravel()]  # (N_grid^2, 2)
    elif len(free_cols) == 3:
        G1, G2, G3 = np.meshgrid(grids[0], grids[1], grids[2], indexing='ij')
        GRID = np.c_[G1.ravel(), G2.ravel(), G3.ravel()]  # (N_grid^3, 3)
    else:
        print(Fore.RED + f"❌ Zu viele freie Parameter: {len(free_cols)}")
        return None
    
    # Baue VOLLE X-Matrix (mit fixiertem Faktor)
    X_full = np.zeros((GRID.shape[0], len(factor_cols)))
    for i, free_i in enumerate(free_indices):
        X_full[:, free_i] = GRID[:, i]
    X_full[:, fixed_idx] = fixed_val
    
    # BoFire-Vorhersage
    print(Fore.CYAN + f"   Vorhersage an {GRID.shape[0]} Gitterpunkten...", end='', flush=True)
    MU, SIGMA = predict_botorch_wrapper(strategy, X_full, factor_cols, bounds)
    print(Fore.GREEN + " ✓")
    
    # Finde Maximum (ignoriere NaNs)
    valid_mask = ~np.isnan(MU)
    if np.sum(valid_mask) == 0:
        print(Fore.RED + f"   ❌ Alle Vorhersagen sind NaN")
        return None
    
    best_grid_idx = np.nanargmax(MU)
    best_mu = float(MU[best_grid_idx])
    best_sigma = float(SIGMA[best_grid_idx])
    best_X_full = X_full[best_grid_idx, :]
    
    # Rekonstruiere Faktor-Werte
    opt_dict = {factor_cols[i]: float(best_X_full[i]) for i in range(len(factor_cols))}
    
    print(Fore.GREEN + f"\n   ✓ Modell-Optimum gefunden:")
    print(Fore.YELLOW + f"     Vorhersage ({target_col}): {best_mu:.4f} ± {best_sigma:.4f}")
    
    for col, val in opt_dict.items():
        print(Fore.YELLOW + f"     {col}: {val:.4f}")
    
    return {
        'factor_values': opt_dict,
        'predicted_target': best_mu,
        'predicted_sigma': best_sigma,
        'grid_size': GRID.shape[0],
        'fixed_col': fixed_col,
        'fixed_val': fixed_val
    }




def compute_global_mu_range_fixed(strategy, selected_factors, selected_bounds, 
                                   df, target_col, all_factors, all_bounds):
    """
    Berechnet globales Min/Max für eine 3er-Kombination.
    
    Wichtig: selected_factors sind nur 3, aber strategy kennt ALLE Faktoren.
    Fehlende Faktoren werden mit Median gefüllt.
    """
    
    if len(selected_factors) != 3:
        raise ValueError("Benötigt genau 3 Faktoren")
    
    N_grid = 50
    all_mu_values = []
    
    for row, fixed_idx in enumerate([0, 1, 2]):
        factor_name = selected_factors[fixed_idx]
        factor_vals = df[factor_name].values
        slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]
        
        other_dims = [i for i in range(3) if i != fixed_idx]
        dim_i, dim_j = other_dims
        
        xi = np.linspace(selected_bounds[dim_i][0], selected_bounds[dim_i][1], N_grid)
        xj = np.linspace(selected_bounds[dim_j][0], selected_bounds[dim_j][1], N_grid)
        XI, XJ = np.meshgrid(xi, xj)
        
        for slice_val in slice_vals:
            # ✨ Erstelle VOLLE X-Matrix mit ALLEN Faktoren
            X_full = np.zeros((XI.size, len(all_factors)))
            
            # ✨ Finde die INDIZES der 3 Faktoren in all_factors
            idx_0 = all_factors.index(selected_factors[0])
            idx_1 = all_factors.index(selected_factors[1])
            idx_2 = all_factors.index(selected_factors[2])
            
            # Setze die 3 ausgewählten Faktoren
            X_full[:, idx_0] = XI.ravel() if dim_i == 0 else (XJ.ravel() if dim_j == 0 else slice_val)
            X_full[:, idx_1] = XI.ravel() if dim_i == 1 else (XJ.ravel() if dim_j == 1 else slice_val)
            X_full[:, idx_2] = XI.ravel() if dim_i == 2 else (XJ.ravel() if dim_j == 2 else slice_val)
            
            # Fehlende Faktoren mit Median
            for j, af in enumerate(all_factors):
                if af not in selected_factors:
                    X_full[:, j] = np.median(df[af])
            
            MU_slice, _ = predict_botorch_wrapper(strategy, X_full, all_factors, all_bounds)
            all_mu_values.extend(MU_slice)
    
    if len(all_mu_values) == 0 or np.all(np.isnan(all_mu_values)):
        print(Fore.RED + "   ❌ Alle Vorhersagen sind NaN – springe diese Kombination")
        return None, None
    
    global_min = float(np.nanmin(all_mu_values))
    global_max = float(np.nanmax(all_mu_values))
    
    print(Fore.YELLOW + f" Globale Range: {global_min:.4f} – {global_max:.4f}")
    
    return global_min, global_max






# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def visualize_3d_scientific_multipanel(factor_cols, bounds, strategy, df, target_col, OUTPUT_DIR):
    """
    Scientific publication style: 6x verschiedene 3D-Perspektiven in einem Figure.
    ✨ FIX für 4+ Faktoren: Erste 3 visualisieren, Rest auf Median
    """
    
    if len(factor_cols) < 3:
        return
    
    print(Fore.CYAN + "\n → Scientific Multi-Panel (6 Perspektiven)...")
    
    try:
        # Grid für Vorhersagen
        N_grid = 12
        g_axes = [np.linspace(bounds[i][0], bounds[i][1], N_grid) for i in range(3)]
        
        # Erzeuge 3D-Gitter für ERSTE 3 Faktoren
        X1, X2, X3 = np.meshgrid(g_axes[0], g_axes[1], g_axes[2], indexing='ij')
        points_3d = np.c_[X1.ravel(), X2.ravel(), X3.ravel()]  # (N_grid^3, 3)
        
        # ✨ KRITISCH: Erweitere zu VOLLER X-Matrix
        X_full = np.zeros((points_3d.shape[0], len(factor_cols)))
        
        # Erste 3 Spalten aus dem Gitter
        X_full[:, 0] = points_3d[:, 0]
        X_full[:, 1] = points_3d[:, 1]
        X_full[:, 2] = points_3d[:, 2]
        
        # Übrige Faktoren (4+) auf Median setzen
        for idx in range(3, len(factor_cols)):
            X_full[:, idx] = np.median(df[factor_cols[idx]])
        
        # Vorhersage mit KOMPLETTER Matrix
        MU_flat, _ = predict_botorch_wrapper(strategy, X_full, factor_cols, bounds)
        
        # 6 verschiedene Kamera-Perspektiven
        camera_positions = [
            dict(x=2, y=2, z=1.5),
            dict(x=-2, y=2, z=1.5),
            dict(x=2, y=-2, z=1.5),
            dict(x=-2, y=-2, z=1.5),
            dict(x=0, y=0, z=2.5),
            dict(x=1.5, y=1.5, z=0.5),
        ]
        
        camera_titles = [
            "Front-Right View",
            "Front-Left View",
            "Back-Right View",
            "Back-Left View",
            "Top View",
            "Bottom-Angle View"
        ]
        
        # Erstelle 2x3 Subplots
        fig = make_subplots(
            rows=2, cols=3,
            specs=[
                [{'type': 'scatter3d'}, {'type': 'scatter3d'}, {'type': 'scatter3d'}],
                [{'type': 'scatter3d'}, {'type': 'scatter3d'}, {'type': 'scatter3d'}]
            ],
            subplot_titles=camera_titles,
            vertical_spacing=0.12,
            horizontal_spacing=0.08
        )
        
        # Für jeden Subplot
        for idx, (row, col) in enumerate([(1,1), (1,2), (1,3), (2,1), (2,2), (2,3)]):
            camera = camera_positions[idx]
            
            # Surface Trace (Volumen-Rendering)
            fig.add_trace(
                go.Scatter3d(
                    x=X1.ravel(),
                    y=X2.ravel(),
                    z=X3.ravel(),
                    mode='markers',
                    marker=dict(
                        size=3,
                        color=MU_flat,
                        colorscale='Viridis',
                        showscale=(idx == 0),
                        colorbar=dict(
                            title=f"Predicted {target_col}",
                            x=1.02,
                            len=0.4
                        ),
                        opacity=0.6
                    ),
                    name='BoFire Surface',
                    showlegend=(idx == 0),
                    hoverinfo='skip'
                ),
                row=row, col=col
            )
            
            # Messdaten als größere Punkte (nur erste 3 Faktoren anzeigen)
            fig.add_trace(
                go.Scatter3d(
                    x=df[factor_cols[0]],
                    y=df[factor_cols[1]],
                    z=df[factor_cols[2]],
                    mode='markers',
                    marker=dict(
                        size=8,
                        color=df[target_col],
                        colorscale='Reds',
                        showscale=False,
                        line=dict(color='darkred', width=1),
                        opacity=0.9
                    ),
                    name='Measured Data',
                    showlegend=(idx == 0),
                    hovertemplate=f'{factor_cols[0]}: %{{x:.2f}}<br>' +
                                 f'{factor_cols[1]}: %{{y:.2f}}<br>' +
                                 f'{factor_cols[2]}: %{{z:.2f}}<br>' +
                                 f'{target_col}: %{{marker.color:.2f}}'
                ),
                row=row, col=col
            )
            
            # Update scene für diesen Subplot
            scene_name = f'scene{idx+1}' if idx > 0 else 'scene'
            fig.update_layout(**{
                scene_name: dict(
                    xaxis=dict(title=factor_cols[0], gridcolor='lightgray', showgrid=True),
                    yaxis=dict(title=factor_cols[1], gridcolor='lightgray', showgrid=True),
                    zaxis=dict(title=factor_cols[2], gridcolor='lightgray', showgrid=True),
                    camera=dict(eye=camera),
                    aspectmode='cube'
                )
            })
        
        # Globales Layout
        fig.update_layout(
            title_text=f'3D BoFire Model - Multi-View Analysis of {target_col}',
            title_font_size=18,
            height=1000,
            width=1600,
            showlegend=True,
            legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.8)'),
            font=dict(size=10, family='Arial')
        )
        
        fig.write_html(str(OUTPUT_DIR / '3d_scientific_multipanel.html'))
        print(Fore.CYAN + f" ✓ Multi-Panel (6 Perspektiven) gespeichert")
        
    except Exception as e:
        print(Fore.YELLOW + f" ⚠ Fehler bei Multi-Panel: {e}")




def visualize_3d_optimization_landscape_universal(factor_cols, bounds, strategy,
                                                  df, target_col, top_conditions, OUTPUT_DIR):
    """3D Optimization Landscape mit BoFire-Vorhersagen."""
    from itertools import combinations as combinations_import
    
    factor_triplets = list(combinations_import(range(len(factor_cols)), 3))
    
    for triplet_idx, (i, j, k) in enumerate(factor_triplets):
        selected_factors = [factor_cols[i], factor_cols[j], factor_cols[k]]
        selected_bounds = [bounds[i], bounds[j], bounds[k]]
        
        print(Fore.CYAN + f"\n → 3D Landscape: {selected_factors[0]} vs {selected_factors[1]} vs {selected_factors[2]}")
        
        try:
            # Echtes 3D-Gitter
            N_grid = 8
            g_axes = [np.linspace(selected_bounds[dim][0], selected_bounds[dim][1], N_grid) 
                      for dim in range(3)]
            X1, X2, X3 = np.meshgrid(g_axes[0], g_axes[1], g_axes[2], indexing='ij')
            points_3d = np.c_[X1.ravel(), X2.ravel(), X3.ravel()]
            
            # Erweitere auf volle Dimensionalität
            X_full = np.zeros((points_3d.shape[0], len(factor_cols)))
            X_full[:, i] = points_3d[:, 0]
            X_full[:, j] = points_3d[:, 1]
            X_full[:, k] = points_3d[:, 2]
            
            # Fehlende Faktoren mit Median füllen
            for dim in range(len(factor_cols)):
                if dim not in [i, j, k]:
                    X_full[:, dim] = np.median(df[factor_cols[dim]])
            
            # BoFire-Vorhersage
            MU_full, _ = predict_botorch_wrapper(strategy, X_full, factor_cols, bounds)
            
            # Plotly Isosurface
            fig = go.Figure()
            fig.add_trace(go.Isosurface(
                x=X1.ravel(),
                y=-X2.ravel(),
                z=X3.ravel(),
                value=MU_full,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title=f"Predicted {target_col}"),
                opacity=0.7,
                name='BoFire Landscape'
            ))
            
            # Achsen-Limits anpassen (optional, aber sauber)
            y_min = X2.min()
            y_max = X2.max()
            
            # Top-3 Punkte
            for idx, cond in enumerate(top_conditions[:3]):
                x_opt = cond.get(selected_factors[0])
                y_opt = cond.get(selected_factors[1])
                z_opt = cond.get(selected_factors[2])
                
                if x_opt is not None and y_opt is not None and z_opt is not None:
                    fig.add_trace(go.Scatter3d(
                        x=[x_opt], y=[y_opt], z=[z_opt],
                        mode='markers',
                        marker=dict(
                            size=15,
                            symbol='diamond',
                            color=['gold', 'silver', '#CD7F32'][idx],
                            line=dict(color='black', width=2)
                        ),
                        name=f"Top {idx+1}"
                    ))
            
            fig.update_layout(
                scene=dict(
                    xaxis_title=selected_factors[0],
                    yaxis=dict(
                        title=selected_factors[1],
                        range=[-y_min, -y_max]  # invertierte Reihenfolge
                    ),
                    zaxis_title=selected_factors[2],
                    camera=dict(eye=dict(x=1.5, y=1.5, z=1.3))
                ),
                width=1100,
                height=900,
                showlegend=True,
                margin=dict(r=200)
            )   
            
            filename = f'3d_optimization_landscape_{triplet_idx}.html' if triplet_idx > 0 else '3d_optimization_landscape.html'
            fig.write_html(str(OUTPUT_DIR / filename))
            print(Fore.CYAN + f" ✓ Isosurface gespeichert")
            
        except Exception as e:
            print(Fore.YELLOW + f" ⚠ Fehler: {e}")


# ============================================================================
# 3D CONTOUR PANELS (Wissenschaftlicher Stil)
# ============================================================================

def visualize_3d_contour_panels_separate(
        factor_cols, bounds, strategy, df, target_col, OUTPUT_DIR,
        global_min=None, global_max=None):
    """
    Erstellt 9 separate PNG-Plots (3x3 Grid) als einzelne Dateien.
    Optional mit einheitlicher Colorbar-Skalierung global_min/global_max.
    """
    if len(factor_cols) != 3:
        return

    print(Fore.CYAN + "\n → 3D Contour Panels (einzelne Dateien)...")

    N_grid = 50
    contour_dir = OUTPUT_DIR / 'contour_panels'
    contour_dir.mkdir(parents=True, exist_ok=True)

    # Falls keine global_min/max übergeben → lokal pro Plot
    use_global_range = (global_min is not None) and (global_max is not None)
    if use_global_range:
        print(Fore.YELLOW + f"   Verwende globale Colorbar-Range: {global_min:.4f} – {global_max:.4f}")

    for row, fixed_idx in enumerate([0, 1, 2]):
        factor_name = factor_cols[fixed_idx]
        factor_vals = df[factor_name].values
        slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]

        other_dims = [i for i in range(3) if i != fixed_idx]
        dim_i, dim_j = other_dims
        xi_name = factor_cols[dim_i]
        xj_name = factor_cols[dim_j]

        xi = np.linspace(bounds[dim_i][0], bounds[dim_i][1], N_grid)
        xj = np.linspace(bounds[dim_j][0], bounds[dim_j][1], N_grid)
        XI, XJ = np.meshgrid(xi, xj)

        for col, slice_val in enumerate(slice_vals):
            print(Fore.CYAN + f"   [{row},{col}] {factor_name}={slice_val:.3f}...", end='', flush=True)

            X_slice = np.zeros((XI.size, len(factor_cols)))
            X_slice[:, dim_i] = XI.ravel()
            X_slice[:, dim_j] = XJ.ravel()
            X_slice[:, fixed_idx] = slice_val

            MU_slice, _ = predict_botorch_wrapper(strategy, X_slice, factor_cols, bounds)
            MU_grid = MU_slice.reshape(XI.shape)

            fig, ax = plt.subplots(figsize=(8, 7))

            if use_global_range:
                levels = np.linspace(global_min, global_max, 15)
                im = ax.contourf(
                    XI, XJ, MU_grid,
                    levels=levels,
                    cmap='viridis',
                    alpha=0.9,
                    vmin=global_min,
                    vmax=global_max,
                )
            else:
                im = ax.contourf(XI, XJ, MU_grid, levels=15, cmap='viridis', alpha=0.9)

            cs = ax.contour(XI, XJ, MU_grid, levels=8, colors='black',
                            alpha=0.3, linewidths=0.5)
            ax.clabel(cs, inline=True, fontsize=8, fmt='%.2f')

            cbar = plt.colorbar(im, ax=ax, label=target_col, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=10)

            ax.set_xlabel(factor_cols[dim_i], fontweight='bold', fontsize=12)
            ax.set_ylabel(factor_cols[dim_j], fontweight='bold', fontsize=12)
            ax.set_title(f'{factor_cols[fixed_idx]} = {slice_val:.2f}', 
                         fontweight='bold', fontsize=13, pad=10)            


            filename = f'contour_row{row}_col{col}_{factor_name}_{slice_val:.2f}.png'
            filepath = contour_dir / filename
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()

            print(Fore.GREEN + " ✓")


def visualize_3d_contour_panels_individual_new(factor_cols, bounds, strategy, df, target_col, output_dir):
    """
    Erstellt 9 EINZELNE PNG-Plots mit INDIVIDUELLEN Colorbars.
    Identisch zur visualize_3d_contour_panels_separate, aber OHNE use_global_range.
    """
    
    if len(factor_cols) != 3:
        print(Fore.YELLOW + "⚠️ Benötigt genau 3 Faktoren")
        return

    print(Fore.CYAN + "\n → 3D Contour Panels (INDIVIDUELLE Colorbars)...")

    N_grid = 50
    contour_dir = output_dir / 'contour_panels_individual'
    contour_dir.mkdir(parents=True, exist_ok=True)

    for row, fixed_idx in enumerate([0, 1, 2]):
        factor_name = factor_cols[fixed_idx]
        factor_vals = df[factor_name].values
        slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]

        other_dims = [i for i in range(3) if i != fixed_idx]
        dim_i, dim_j = other_dims

        xi = np.linspace(bounds[dim_i][0], bounds[dim_i][1], N_grid)
        xj = np.linspace(bounds[dim_j][0], bounds[dim_j][1], N_grid)
        XI, XJ = np.meshgrid(xi, xj)

        for col, slice_val in enumerate(slice_vals):
            print(Fore.CYAN + f"   [{row},{col}] {factor_name}={slice_val:.3f}...", end='', flush=True)

            X_slice = np.zeros((XI.size, len(factor_cols)))
            X_slice[:, dim_i] = XI.ravel()
            X_slice[:, dim_j] = XJ.ravel()
            X_slice[:, fixed_idx] = slice_val

            MU_slice, _ = predict_botorch_wrapper(strategy, X_slice, factor_cols, bounds)
            MU_grid = MU_slice.reshape(XI.shape)

            fig, ax = plt.subplots(figsize=(8, 7))

            # INDIVIDUELLE Colorbars – KEINE globalen Limits
            im = ax.contourf(XI, XJ, MU_grid, levels=15, cmap='viridis', alpha=0.9)

            cs = ax.contour(XI, XJ, MU_grid, levels=8, colors='black',
                            alpha=0.3, linewidths=0.5)
            ax.clabel(cs, inline=True, fontsize=8, fmt='%.2f')

            cbar = plt.colorbar(im, ax=ax, label=target_col, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=10)

            # Messdaten
            tolerance = (bounds[fixed_idx][1] - bounds[fixed_idx][0]) / 5
            df_subset = df[np.abs(df[factor_cols[fixed_idx]].values - slice_val) <= tolerance]
            
            if len(df_subset) > 0:
                ax.scatter(df_subset[factor_cols[dim_i]], 
                          df_subset[factor_cols[dim_j]], 
                          s=120, c='white', marker='X', 
                          edgecolor='red', linewidth=1.5, 
                          zorder=10, alpha=0.9)

            ax.set_xlabel(factor_cols[dim_i], fontweight='bold', fontsize=12)
            ax.set_ylabel(factor_cols[dim_j], fontweight='bold', fontsize=12)
            ax.set_title(f'{factor_cols[fixed_idx]} = {slice_val:.2f}', 
                         fontweight='bold', fontsize=13, pad=10)            

            filename = f'contour_row{row}_col{col}_{factor_name}_{slice_val:.2f}.png'
            filepath = contour_dir / filename
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()

            print(Fore.GREEN + " ✓")

    print(Fore.GREEN + f"\n✓ 9 Plots mit INDIVIDUELLEN Colorbars gespeichert")
    print(Fore.GREEN + f"   Verzeichnis: {contour_dir}")

# ============================================================================
# 3D CONTOUR PANELS MIT EINHEITLICHER COLORBAR
# ============================================================================

def visualize_3d_contour_panels_unified_colorbar(
        factor_cols, bounds, strategy, df, target_col, output_dir,
        global_min=None, global_max=None, triplet_name=""):
    """
    Erstellt 3x3 Figure mit EINHEITLICHER Colorbar.
    
    Wenn global_min/max nicht übergeben → berechne lokal.
    triplet_name: z.B. "combination_0" für mehrere Kombinationen.
    """
    
    if len(factor_cols) != 3:
        print(Fore.YELLOW + "⚠️ visualize_3d_contour_panels_unified_colorbar benötigt genau 3 Faktoren")
        return
    
    print(Fore.CYAN + "   → 3x3 Figure mit EINHEITLICHER Colorbar...")
    
    N_grid = 50
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Falls keine Limits → berechne global
    use_local = (global_min is None) or (global_max is None)
    
    if use_local:
        all_mu_values = []
        for row, fixed_idx in enumerate([0, 1, 2]):
            factor_name = factor_cols[fixed_idx]
            factor_vals = df[factor_name].values
            slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]
            
            other_dims = [i for i in range(3) if i != fixed_idx]
            dim_i, dim_j = other_dims
            
            xi = np.linspace(bounds[dim_i][0], bounds[dim_i][1], N_grid)
            xj = np.linspace(bounds[dim_j][0], bounds[dim_j][1], N_grid)
            XI, XJ = np.meshgrid(xi, xj)
            
            for slice_val in slice_vals:
                X_slice = np.zeros((XI.size, len(factor_cols)))
                X_slice[:, dim_i] = XI.ravel()
                X_slice[:, dim_j] = XJ.ravel()
                X_slice[:, fixed_idx] = slice_val
                
                MU_slice, _ = predict_botorch_wrapper(strategy, X_slice, factor_cols, bounds)
                all_mu_values.extend(MU_slice)
        
        global_min = float(np.nanmin(all_mu_values))
        global_max = float(np.nanmax(all_mu_values))
        print(Fore.YELLOW + f"     Globale Range: {global_min:.4f} – {global_max:.4f}")
    
    # Erstelle 3x3 Figure
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    
    plot_idx = 0
    
    for row, fixed_idx in enumerate([0, 1, 2]):
        factor_name = factor_cols[fixed_idx]
        factor_vals = df[factor_name].values
        slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]
        
        other_dims = [i for i in range(3) if i != fixed_idx]
        dim_i, dim_j = other_dims
        
        xi = np.linspace(bounds[dim_i][0], bounds[dim_i][1], N_grid)
        xj = np.linspace(bounds[dim_j][0], bounds[dim_j][1], N_grid)
        XI, XJ = np.meshgrid(xi, xj)
        
        for col, slice_val in enumerate(slice_vals):
            ax = axes[row, col]
            
            print(Fore.CYAN + f"     [{row},{col}] {factor_name}={slice_val:.3f}...", end='', flush=True)
            
            X_slice = np.zeros((XI.size, len(factor_cols)))
            X_slice[:, dim_i] = XI.ravel()
            X_slice[:, dim_j] = XJ.ravel()
            X_slice[:, fixed_idx] = slice_val
            
            MU_slice, _ = predict_botorch_wrapper(strategy, X_slice, factor_cols, bounds)
            MU_grid = MU_slice.reshape(XI.shape)
            
            # Contour mit GLOBALEN Limits
            levels = np.linspace(global_min, global_max, 15)
            im = ax.contourf(XI, XJ, MU_grid, levels=levels, cmap='viridis', 
                            vmin=global_min, vmax=global_max, alpha=0.9)
            
            cs = ax.contour(XI, XJ, MU_grid, levels=8, colors='black', alpha=0.3, linewidths=0.5)
            ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
            
            # Messdaten als X
            tolerance = (bounds[fixed_idx][1] - bounds[fixed_idx][0]) / 5
            df_subset = df[np.abs(df[factor_cols[fixed_idx]].values - slice_val) <= tolerance]
            
            if len(df_subset) > 0:
                ax.scatter(df_subset[factor_cols[dim_i]], 
                          df_subset[factor_cols[dim_j]], 
                          s=120, c='white', marker='X', 
                          edgecolor='red', linewidth=1.5, 
                          zorder=10, alpha=0.9)
            
            ax.set_xlabel(factor_cols[dim_i], fontweight='bold', fontsize=10)
            ax.set_ylabel(factor_cols[dim_j], fontweight='bold', fontsize=10)
            ax.set_title(f'{factor_cols[fixed_idx]} = {slice_val:.2f}', 
                        fontweight='bold', fontsize=11, pad=8)
            
            print(Fore.GREEN + " ✓")
            plot_idx += 1
    
    # EINE gemeinsame Colorbar für alle Subplots
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    norm = plt.Normalize(vmin=global_min, vmax=global_max)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(target_col, fontweight='bold', fontsize=11)
    
    fig.suptitle(f'3D Contour Panels - UNIFIED Colorbar\n{" / ".join(factor_cols)}', 
                fontsize=14, fontweight='bold', y=0.995)
    
    # Speichern
    filename = f'contour_3x3_unified_colorbar_{triplet_name}.png' if triplet_name else 'contour_3x3_unified_colorbar.png'
    filepath = output_dir / filename
    plt.tight_layout(rect=[0, 0, 0.9, 0.99])
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(Fore.GREEN + f"\n   ✓ 3x3 Figure mit EINHEITLICHER Colorbar gespeichert")


# ============================================================================
# ALL COMBINATIONS: 3D CONTOUR PANELS FÜR ALLE 3ER-KOMBINATIONEN
# ============================================================================

def visualize_3d_contour_panels_all_combinations(factor_cols, bounds, strategy, df, target_col, output_dir):
    """
    Erstellt 3D Contour-Panels (3x3) für ALLE 3er-Kombinationen aus N Faktoren.
    Für jede Kombination: 3x3 Grid mit einheitlicher Colorbar + 9 individuelle Plots.
    """
    
    from itertools import combinations
    
    if len(factor_cols) < 3:
        print(Fore.YELLOW + "⚠️ Benötigt mindestens 3 Faktoren")
        return
    
    print(Fore.CYAN + "\n → 3D Contour Panels für ALLE Kombinationen...")
    
    # Alle 3er-Kombinationen
    factor_triplets = list(combinations(range(len(factor_cols)), 3))
    
    print(Fore.YELLOW + f"   Insgesamt: {len(factor_triplets)} Kombinationen")
    
    for triplet_idx, (i, j, k) in enumerate(factor_triplets):
        selected_factors = [factor_cols[i], factor_cols[j], factor_cols[k]]
        selected_bounds = [bounds[i], bounds[j], bounds[k]]
        
        print(Fore.CYAN + f"\n   === Kombination {triplet_idx + 1}/{len(factor_triplets)}: {selected_factors[0]} vs {selected_factors[1]} vs {selected_factors[2]} ===")
        
        # Globale Min/Max für diese Kombination
        global_min, global_max = compute_global_mu_range_fixed(
            strategy, selected_factors, selected_bounds, df, target_col,
            factor_cols, bounds  
        )

        
        # 3x3 Figure mit EINHEITLICHER Colorbar
        visualize_3d_contour_panels_unified_colorbar(
            selected_factors, selected_bounds, strategy, df, target_col, output_dir,
            global_min=global_min, global_max=global_max,
            triplet_name=f"combination_{triplet_idx}"
        )
        
        # 9 EINZELNE Plots mit INDIVIDUELLEN Colorbars
        visualize_3d_contour_panels_individual_for_combination(
            selected_factors, selected_bounds, strategy, df, target_col, output_dir,
            triplet_name=f"combination_{triplet_idx}"
        )


# ============================================================================
# INDIVIDUAL CONTOUR PANELS FÜR EINE SPEZIFISCHE KOMBINATION
# ============================================================================

def visualize_3d_contour_panels_individual_for_combination(factor_cols, bounds, strategy, df, target_col, output_dir, triplet_name=""):
    """
    Erstellt 9 EINZELNE PNG-Plots mit INDIVIDUELLEN Colorbars für eine spezifische Faktor-Kombination.
    """
    
    if len(factor_cols) != 3:
        print(Fore.YELLOW + "⚠️ Benötigt genau 3 Faktoren")
        return

    try:
        N_grid = 50
        contour_dir = output_dir / f'contour_panels_individual_{triplet_name}'
        contour_dir.mkdir(parents=True, exist_ok=True)

        for row, fixed_idx in enumerate([0, 1, 2]):
            factor_name = factor_cols[fixed_idx]
            factor_vals = df[factor_name].values
            slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]

            other_dims = [i for i in range(3) if i != fixed_idx]
            dim_i, dim_j = other_dims

            xi = np.linspace(bounds[dim_i][0], bounds[dim_i][1], N_grid)
            xj = np.linspace(bounds[dim_j][0], bounds[dim_j][1], N_grid)
            XI, XJ = np.meshgrid(xi, xj)

            for col, slice_val in enumerate(slice_vals):
                print(Fore.CYAN + f"      [{row},{col}] {factor_name}={slice_val:.3f}...", end='', flush=True)

                X_slice = np.zeros((XI.size, len(factor_cols)))
                X_slice[:, dim_i] = XI.ravel()
                X_slice[:, dim_j] = XJ.ravel()
                X_slice[:, fixed_idx] = slice_val

                MU_slice, _ = predict_botorch_wrapper(strategy, X_slice, factor_cols, bounds)
                MU_grid = MU_slice.reshape(XI.shape)

                fig, ax = plt.subplots(figsize=(8, 7))

                # INDIVIDUELLE Colorbars
                im = ax.contourf(XI, XJ, MU_grid, levels=15, cmap='viridis', alpha=0.9)

                cs = ax.contour(XI, XJ, MU_grid, levels=8, colors='black',
                                alpha=0.3, linewidths=0.5)
                ax.clabel(cs, inline=True, fontsize=8, fmt='%.2f')

                cbar = plt.colorbar(im, ax=ax, label=target_col, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=10)

                # Messdaten
                tolerance = (bounds[fixed_idx][1] - bounds[fixed_idx][0]) / 5
                df_subset = df[np.abs(df[factor_cols[fixed_idx]].values - slice_val) <= tolerance]
                
                if len(df_subset) > 0:
                    ax.scatter(df_subset[factor_cols[dim_i]], 
                              df_subset[factor_cols[dim_j]], 
                              s=120, c='white', marker='X', 
                              edgecolor='red', linewidth=1.5, 
                              zorder=10, alpha=0.9)

                ax.set_xlabel(factor_cols[dim_i], fontweight='bold', fontsize=12)
                ax.set_ylabel(factor_cols[dim_j], fontweight='bold', fontsize=12)
                ax.set_title(f'{factor_cols[fixed_idx]} = {slice_val:.2f}', 
                             fontweight='bold', fontsize=13, pad=10)

                filename = f'contour_row{row}_col{col}_{factor_name}_{slice_val:.2f}.png'
                filepath = contour_dir / filename
                plt.tight_layout()
                plt.savefig(filepath, dpi=150, bbox_inches='tight')
                plt.close()

                print(Fore.GREEN + " ✓")

        print(Fore.GREEN + f"\n   ✓ 9 Plots mit INDIVIDUELLEN Colorbars ({triplet_name})")
        
    except Exception as e:
        print(Fore.RED + f"\n   ❌ Fehler: {e}")
        import traceback
        traceback.print_exc()

def visualize_3d_contour_panels_fixed_slices(factor_cols, bounds, strategy, df, target_col, output_dir):
    """
    Erstellt 3D Contour-Panels (3x3) mit FESTEN Parameter-Slices.
    
    Ideal für 4+ Faktoren: Wähle 3 Faktoren für die Visualisierung aus,
    halte die anderen auf ihren MEDIAN-Werten.
    
    Beispiel: Bei 4 Faktoren [A, B, C, D]
    → Visualisiere immer die BESTEN 3 zusammen (z.B. A, B, C)
    → D wird auf Median fixiert
    """
    
    if len(factor_cols) < 3:
        print(Fore.YELLOW + "⚠️ Benötigt mindestens 3 Faktoren")
        return
    
    print(Fore.CYAN + "\n → 3D Contour Panels mit FESTEN Slices...")
    
    # Wähle die ERSTEN 3 Faktoren (die "wichtigsten")
    selected_factors = factor_cols[:3]
    selected_bounds = bounds[:3]
    
    print(Fore.YELLOW + f"   Visualisiere: {selected_factors}")
    print(Fore.YELLOW + f"   Fixiere übrige auf Median: {factor_cols[3:]}")
    
    N_grid = 50
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Berechne globale Min/Max
    all_mu_values = []
    
    for row, fixed_idx in enumerate([0, 1, 2]):
        factor_name = selected_factors[fixed_idx]
        factor_vals = df[factor_name].values
        slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]
        
        other_dims = [i for i in range(3) if i != fixed_idx]
        dim_i, dim_j = other_dims
        
        xi = np.linspace(selected_bounds[dim_i][0], selected_bounds[dim_i][1], N_grid)
        xj = np.linspace(selected_bounds[dim_j][0], selected_bounds[dim_j][1], N_grid)
        XI, XJ = np.meshgrid(xi, xj)
        
        for slice_val in slice_vals:
            # ✨ Erstelle VOLLE X-Matrix mit ALLEN Faktoren
            X_full = np.zeros((XI.size, len(factor_cols)))
            
            # Die 3 visualisierten Faktoren
            X_full[:, dim_i] = XI.ravel()
            X_full[:, dim_j] = XJ.ravel()
            X_full[:, fixed_idx] = slice_val
            
            # Übrige Faktoren auf Median
            for idx in range(len(factor_cols)):
                if idx not in [dim_i, dim_j, fixed_idx]:
                    X_full[:, idx] = np.median(df[factor_cols[idx]])
            
            MU_slice, _ = predict_botorch_wrapper(strategy, X_full, factor_cols, bounds)
            all_mu_values.extend(MU_slice)
    
    if len(all_mu_values) == 0 or np.all(np.isnan(all_mu_values)):
        print(Fore.RED + "   ❌ Alle Vorhersagen sind NaN – abgebrochen")
        return
    
    global_min = float(np.nanmin(all_mu_values))
    global_max = float(np.nanmax(all_mu_values))
    
    print(Fore.YELLOW + f"   Globale Range: {global_min:.4f} – {global_max:.4f}")
    
    # ========================================================================
    # 3x3 FIGURE MIT EINHEITLICHER COLORBAR
    # ========================================================================
    
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    
    for row, fixed_idx in enumerate([0, 1, 2]):
        factor_name = selected_factors[fixed_idx]
        factor_vals = df[factor_name].values
        slice_vals = [factor_vals.min(), np.median(factor_vals), factor_vals.max()]
        
        other_dims = [i for i in range(3) if i != fixed_idx]
        dim_i, dim_j = other_dims
        
        xi = np.linspace(selected_bounds[dim_i][0], selected_bounds[dim_i][1], N_grid)
        xj = np.linspace(selected_bounds[dim_j][0], selected_bounds[dim_j][1], N_grid)
        XI, XJ = np.meshgrid(xi, xj)
        
        for col, slice_val in enumerate(slice_vals):
            ax = axes[row, col]
            
            print(Fore.CYAN + f"   [{row},{col}] {factor_name}={slice_val:.3f}...", end='', flush=True)
            
            # Volle X-Matrix
            X_full = np.zeros((XI.size, len(factor_cols)))
            X_full[:, dim_i] = XI.ravel()
            X_full[:, dim_j] = XJ.ravel()
            X_full[:, fixed_idx] = slice_val
            
            # Übrige Faktoren auf Median
            for idx in range(len(factor_cols)):
                if idx not in [dim_i, dim_j, fixed_idx]:
                    X_full[:, idx] = np.median(df[factor_cols[idx]])
            
            MU_slice, _ = predict_botorch_wrapper(strategy, X_full, factor_cols, bounds)
            MU_grid = MU_slice.reshape(XI.shape)
            
            # Contour mit GLOBALEN Limits
            levels = np.linspace(global_min, global_max, 15)
            im = ax.contourf(XI, XJ, MU_grid, levels=levels, cmap='viridis', 
                            vmin=global_min, vmax=global_max, alpha=0.9)
            
            cs = ax.contour(XI, XJ, MU_grid, levels=8, colors='black', alpha=0.3, linewidths=0.5)
            ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
            
            # Messdaten als X
            tolerance = (selected_bounds[fixed_idx][1] - selected_bounds[fixed_idx][0]) / 5
            df_subset = df[np.abs(df[selected_factors[fixed_idx]].values - slice_val) <= tolerance]
            
            if len(df_subset) > 0:
                ax.scatter(df_subset[selected_factors[dim_i]], 
                          df_subset[selected_factors[dim_j]], 
                          s=120, c='white', marker='X', 
                          edgecolor='red', linewidth=1.5, 
                          zorder=10, alpha=0.9)
            
            ax.set_xlabel(selected_factors[dim_i], fontweight='bold', fontsize=10)
            ax.set_ylabel(selected_factors[dim_j], fontweight='bold', fontsize=10)
            ax.set_title(f'{selected_factors[fixed_idx]} = {slice_val:.2f}', 
                        fontweight='bold', fontsize=11, pad=8)
            
            print(Fore.GREEN + " ✓")
    
    # EINE gemeinsame Colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    norm = plt.Normalize(vmin=global_min, vmax=global_max)
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(target_col, fontweight='bold', fontsize=11)
    
    # Titel mit Info über fixierte Faktoren
    fixed_str = ", ".join([f"{factor_cols[i]}={np.median(df[factor_cols[i]]):.2f}" 
                           for i in range(3, len(factor_cols))])
    fig.suptitle(f'3D Contour Panels - FIXED Slices\n{" / ".join(selected_factors)}\n(Fixed: {fixed_str})', 
                fontsize=13, fontweight='bold', y=0.995)
    
    filepath = output_dir / 'contour_3x3_fixed_slices.png'
    plt.tight_layout(rect=[0, 0, 0.9, 0.97])
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(Fore.GREEN + f"\n   ✓ 3x3 Figure mit FESTEN Slices gespeichert")
    print(Fore.GREEN + f"   📁 {filepath}")




# ============================================================================
# MAIN VISUALIZATION & OPTIMIZATION
# ============================================================================

def visualize_bo(config_path='config.py', factor_cols=None, target_col='Target', verbose=False):
    """Bayesian Optimization mit BoFire für Multi-Parameter-Datensätze."""
    
    
    start_time = time.time()
    
    print(Fore.CYAN + "🚀 Starte BoTorch-BO-Analyse...\n")
    
    # ========================================================================
    # DATA LOADING & PREPARATION
    # ========================================================================
    
    cfg = load_config(config_path)
    data_path  = cfg.get('DATA_PATH')
    sheet_name = cfg.get('SHEET_NAME')
    OUTPUT_DIR = Path(cfg.get('OUTPUT_DIR', 'bo_output'))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    
    # Daten laden
    df = load_data(data_path, sheet_name)
    
    # Automatische Spalten-Erkennung
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 3:
        raise ValueError("Benötigt mindestens 2 Faktoren + 1 Zielvariable (insgesamt 3 numerische Spalten).")
    
    target_col = numeric_cols[-1]
    factor_cols = numeric_cols[:-1][:4]
    
    print(f"✓ Zielspalte: {target_col}")
    print(f"✓ Faktoren: {factor_cols}")
    n_factors = len(factor_cols)
    
    # ========================================================================
    # DATA PREPARATION
    # ========================================================================
    
    df = df.dropna(subset=factor_cols + [target_col]).reset_index(drop=True)
    n_measured = len(df)
    
    if n_measured < 5:
        print(Fore.RED + "⚠️⚠️⚠️ WARNUNG: Sehr wenige Messpunkte!\n")
    elif n_measured < 15:
        print(Fore.YELLOW + "⚠️ Wenige Messpunkte.\n")
    else:
        print(Fore.GREEN + "✅ Ausreichend Messpunkte für zuverlässige Analyse.\n")
    
    print(f"📊 {n_factors} Faktoren, {n_measured} Messungen")
    
    # Bounds aus Daten
    bounds = [(float(df[c].min()), float(df[c].max())) for c in factor_cols]
    
    # ========================================================================
    # BOFIRE SETUP & TRAINING
    # ========================================================================
    
    print(Fore.CYAN + "\n=== BOTORCH MODELL TRAINING ===")
    strategy, domain = setup_botorch_strategy(factor_cols, bounds, df, target_col, maximize=True)
    
    # ========================================================================
    # BO-KANDIDATEN-AUSWAHL
    # ========================================================================

    print(Fore.CYAN + "\n=== BO-KANDIDATEN-AUSWAHL ===")

    next_df = pd.DataFrame(columns=factor_cols + [f"pred_{target_col}", "pred_sigma"])

    try:
        # 1) Kandidaten generieren
        next_df = get_botorch_candidates_wrapper(strategy, factor_cols, bounds, n_candidates=3)
    
        # 2) Vorhersagen für Kandidaten berechnen
        pred_vals = []
        for _, row in next_df.iterrows():
            x_point = row[factor_cols].values.reshape(1, -1)
            mu_pt, sig_pt = predict_botorch_wrapper(strategy, x_point, factor_cols, bounds)
            pred_vals.append((float(mu_pt[0]), float(sig_pt[0])))
    
        # 3) Spalten hinzufügen
        next_df[f'pred_{target_col}'] = [round(v[0], 3) for v in pred_vals]
        next_df['pred_sigma'] = [round(v[1], 3) for v in pred_vals]
    
        print(Fore.GREEN + f"✓ {len(next_df)} Kandidaten mit Vorhersagen")
    
    except Exception as e:
        print(Fore.RED + f"❌ Fehler: {e}")
        import traceback
        traceback.print_exc()

    # Ausgabe der Kandidaten
    rows_next = []
    for n, (_, row) in enumerate(next_df.iterrows(), 1):
        rows_next.append([n] + [round(row[col], 4) for col in factor_cols] +
                         [round(row[f'pred_{target_col}'], 3), round(row['pred_sigma'], 3)])

    print(Fore.GREEN + "\n=== NÄCHSTE 3 BO-MESSPUNKTE ===")
    if rows_next:
        print(tabulate(rows_next, headers=['#'] + factor_cols + [f'pred_{target_col}', 'sigma'], tablefmt='fancy_grid'))

    
    # Für 3D-Visualisierungen
    top_conditions = []
    if not next_df.empty:
        for _, row in next_df.iterrows():
            cond = {col: float(row[col]) for col in factor_cols}
            cond.update({
                'EI': 0.0,
                f'pred_{target_col}': float(row[f'pred_{target_col}']),
                'pred_sigma': float(row['pred_sigma'])
            })
            top_conditions.append(cond)
    
    # ========================================================================
    # MODEL FIT & STATISTICS
    # ========================================================================
    
    print(Fore.YELLOW + "\n=== MODELLGÜTE (STATISTIK) ===")
    

    # Vorhersagen auf Trainingsdaten
    mu_train, sig_train = predict_botorch_wrapper(strategy, df[factor_cols].values, factor_cols, bounds)
    y = df[target_col].values.astype(float)
    
    
    print("\n--- Trainingsdaten Statistik ---")
    print("Y_mean:", strategy['Y_mean'].item())
    print("Y_std:", strategy['Y_std'].item())
    print("Bounds:", strategy['bounds'])
    print("Factor Cols:", strategy['factor_cols'])
    
    from sklearn.metrics import r2_score
    
    from scipy.stats import spearmanr
    print("Spearman:", spearmanr(y, mu_train))


    print("Var(y):       ", np.nanvar(y))
    print("Var(mu_train):", np.nanvar(mu_train))
    print("Corr(y, mu):  ", np.corrcoef(y, mu_train)[0, 1])
    
    print("Sklearn R²:   ", r2_score(y, mu_train))

    
    # R²
    ss_res = np.nansum((y - mu_train)**2)
    ss_tot = np.nansum((y - np.nanmean(y))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    
    stat_rows = [
        ["R²", f"{r2:.4f}"],
        ["N Samples", f"{len(df)}"],
        ["N Factors", f"{n_factors}"]
    ]
    
    print(tabulate(stat_rows, headers=["Metrik", "Wert"], tablefmt="fancy_grid"))
    
    
    # ========================================================================
    # BESTER BEKANNTER PUNKT (AUS TRAININGSDATEN)
    # ========================================================================
    best_idx = df[target_col].idxmax()
    best_row = df.loc[best_idx]

    print(Fore.MAGENTA + "\n=== BESTER BEKANNTER PUNKT (DATEN) ===")

    # Erstelle DataFrame für konsistente Formatierung
    best_point_df = pd.DataFrame({
        **{col: [best_row[col]] for col in factor_cols},
        f'measured_{target_col}': [best_row[target_col]]
    })

    # Formatierte Tabelle
    best_rows = []
    for _, row in best_point_df.iterrows():
        best_rows.append([round(row[col], 4) for col in factor_cols] +
                         [round(row[f'measured_{target_col}'], 3)])

    print(tabulate(best_rows, headers=factor_cols + [f'measured_{target_col}'],
                   tablefmt="fancy_grid"))

    # Speichern als Excel
    best_point_df.to_excel(OUTPUT_DIR / 'bo_best_known_point.xlsx', index=False)
    print(Fore.GREEN + f"\n✓ Bester Punkt gespeichert: bo_best_known_point.xlsx")



    # ========================================================================
    # ✨ NEU: OPTIMUM MIT FIXIERTEM PARAMETER
    # ========================================================================
    
    print(Fore.MAGENTA + "\n=== OPTIMIERUNG MIT FIXIERTEM PARAMETER ===")

    if FIXED_PARAMETER in factor_cols:
        print(Fore.YELLOW + f"Nutze aus config.py: {FIXED_PARAMETER} = {FIXED_PARAMETER_VALUE}")
    
        # 1) Bester gemessener Punkt
        try:
            best_at_fixed = get_best_point_with_fixed_param_measured(
                df, factor_cols, target_col,
                fixed_col=FIXED_PARAMETER, fixed_val=FIXED_PARAMETER_VALUE,
                tol=0.01
            )
        
            if best_at_fixed is not None:
                print(Fore.CYAN + f"\n→ Bester gemessener Punkt bei {FIXED_PARAMETER} = {FIXED_PARAMETER_VALUE}:")
                best_fixed_df = pd.DataFrame({
                    **{col: [best_at_fixed[col]] for col in factor_cols},
                    f'measured_{target_col}': [best_at_fixed[target_col]]
                })
                print(best_fixed_df.to_string())
                best_fixed_df.to_excel(OUTPUT_DIR / f'bo_best_point_at_{FIXED_PARAMETER}_{FIXED_PARAMETER_VALUE:.2f}.xlsx', index=False)
                print(Fore.GREEN + f"✓ Gespeichert")
            else:
                print(Fore.YELLOW + f"⚠ Kein Punkt gefunden nahe {FIXED_PARAMETER} = {FIXED_PARAMETER_VALUE}")
    
        except Exception as e:
           print(Fore.RED + f"❌ Fehler: {e}")
    
        # 2) BoFire-Modell-Optimum
        try:
            opt_result = find_model_optimum_with_fixed_param(
                strategy, factor_cols, bounds, df, target_col,
                fixed_col=FIXED_PARAMETER, fixed_val=FIXED_PARAMETER_VALUE
            )
        
            if opt_result:
                print(Fore.MAGENTA + f"\n=== MODELL-OPTIMUM ===")
                opt_df = pd.DataFrame([opt_result['factor_values']])
                opt_df[f'predicted_{target_col}'] = opt_result['predicted_target']
                opt_df[f'predicted_sigma'] = opt_result['predicted_sigma']
                print(opt_df.to_string())
                opt_df.to_excel(OUTPUT_DIR / f'bo_model_optimum_at_{FIXED_PARAMETER}_{FIXED_PARAMETER_VALUE:.2f}.xlsx', index=False)
                print(Fore.GREEN + f"✓ Gespeichert")
    
        except Exception as e:
            print(Fore.RED + f"❌ Fehler: {e}")



    
    # ========================================================================
    # VISUALIZATIONS
    # ========================================================================
    
    print(Fore.CYAN + "\n=== VISUALISIERUNGEN ===")
    
    # Scatter: Predicted vs. True
    plt.figure(figsize=(5, 5))
    plt.scatter(y, mu_train, s=25, alpha=0.7, c='blue')
    plt.plot([np.nanmin(y), np.nanmax(y)], [np.nanmin(y), np.nanmax(y)], 'k--', lw=1)
    plt.xlabel(f'Measured {target_col}')
    plt.ylabel(f'Predicted {target_col}')
    plt.title('BoFire: Prediction vs. Measured')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fit_pred_vs_true.png', dpi=150)
    plt.close()
    
    # Residuals
    plt.figure(figsize=(6, 4))
    plt.hist(mu_train - y, bins=20, alpha=0.8, color='skyblue')
    plt.xlabel('Residual (Prediction - Measured)')
    plt.ylabel('Count')
    plt.title('Residual Distribution')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fit_residuals_hist.png', dpi=150)
    plt.close()
    
    # 1D Slices
    for dim, c in enumerate(factor_cols):
        fixed = [np.median(df[fc]) for fc in factor_cols]
        grid = np.linspace(bounds[dim][0], bounds[dim][1], 150)
        Xn = np.tile(fixed, (grid.size, 1))
        Xn[:, dim] = grid
        mu, sig = predict_botorch_wrapper(strategy, Xn, factor_cols, bounds)
        
        plt.figure(figsize=(6, 4))
        plt.plot(grid, mu, label='BoFire Mean')
        plt.fill_between(grid, mu-2*sig, mu+2*sig, alpha=0.25, label='±2σ')
        plt.scatter(df[c], df[target_col], s=25, alpha=0.7, c='gray', label='Measured')
        plt.xlabel(c)
        plt.ylabel(target_col)
        plt.title(f'1D Slice: {c} (others fixed)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'slice_1d_{c}.png', dpi=150)
        plt.close()
    
    # 2D Contours + Surface Plots
    pairs = list(combinations(range(len(factor_cols)), 2))
    for (i, j) in pairs:
        ci, cj = factor_cols[i], factor_cols[j]
        xi = np.linspace(bounds[i][0], bounds[i][1], 60)
        xj = np.linspace(bounds[j][0], bounds[j][1], 60)
        XI, XJ = np.meshgrid(xi, xj)
        
        if len(factor_cols) == 2:
            X2 = np.zeros((XI.size, 2))
            X2[:, 0] = XI.ravel()
            X2[:, 1] = XJ.ravel()
            MU_flat, SIG_flat = predict_botorch_wrapper(strategy, X2, factor_cols, bounds)
        else:
            others = [k for k in range(len(factor_cols)) if k not in (i, j)]
            X_full = np.zeros((XI.size, len(factor_cols)))
            X_full[:, i] = XI.ravel()
            X_full[:, j] = XJ.ravel()
            for k in others:
                X_full[:, k] = np.median(df[factor_cols[k]])
            MU_flat, SIG_flat = predict_botorch_wrapper(strategy, X_full, factor_cols, bounds)
        
        MU_grid = MU_flat.reshape(XI.shape)
        SIG_grid = SIG_flat.reshape(XI.shape)
        
        # === Contour Plot (Heatmap) ===
        plt.figure(figsize=(6, 5))
        cs = plt.contourf(XI, XJ, MU_grid, levels=20, cmap='viridis')
        cbar = plt.colorbar(cs, label=f'Predicted {target_col}')
        plt.contour(XI, XJ, MU_grid, levels=8, colors='black', alpha=0.2, linewidths=0.5)
        plt.scatter(df[ci], df[cj], s=20, alpha=0.8, c='white', edgecolor='k', linewidth=0.5)
        plt.xlabel(ci, fontweight='bold')
        plt.ylabel(cj, fontweight='bold')
        plt.title(f'Contour Plot: {ci} vs {cj}', fontweight='bold')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'contour_{ci}_vs_{cj}.png', dpi=150)
        plt.close()
        
        # === 3D Surface Plot (Predicted Values) ===
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Surface
        surf = ax.plot_surface(XI, XJ, MU_grid, cmap='viridis', alpha=0.85, 
                               edgecolor='none', antialiased=True, 
                               vmin=np.nanmin(MU_grid), vmax=np.nanmax(MU_grid))
        
        # Messdaten als Punkte
        measured_x = df[ci].values
        measured_y = df[cj].values
        measured_z = df[target_col].values
        
        ax.scatter(measured_x, measured_y, measured_z, c='red', s=80, 
                  marker='o', edgecolor='darkred', linewidth=1.5, 
                  label='Measured Data', zorder=10, depthshade=False)
        
        ax.set_xlabel(f'\n{ci}', fontweight='bold', fontsize=10)
        ax.set_ylabel(f'\n{cj}', fontweight='bold', fontsize=10)
        
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmax, xmin)  # invertierte Skala
        
        ax.set_zlabel(f'\nPredicted {target_col}', fontweight='bold', fontsize=10)
        ax.set_title(f'2D Surface: {ci} vs {cj}\n(Others @ Median)', fontsize=12, fontweight='bold', pad=20)
        
        # Colorbar
        cbar = fig.colorbar(surf, ax=ax, label=f'Predicted {target_col}', shrink=0.6, pad=0.1)
        ax.legend(loc='upper left', fontsize=9)
        ax.view_init(elev=25, azim=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'surface_2d_{ci}_vs_{cj}.png', dpi=150)
        plt.close()
        print(Fore.GREEN + f" ✓ 2D Surface: {ci} vs {cj}")
        
        # === Uncertainty Surface (Prediction Sigma) ===
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        surf_unc = ax.plot_surface(XI, XJ, SIG_grid, cmap='Reds', alpha=0.85,
                                   edgecolor='none', antialiased=True,
                                   vmin=np.nanmin(SIG_grid), vmax=np.nanmax(SIG_grid))
        
        ax.set_xlabel(f'\n{ci}', fontweight='bold', fontsize=10)
        ax.set_ylabel(f'\n{cj}', fontweight='bold', fontsize=10)
        
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmax, xmin)  # invertierte Skala
        
        ax.set_zlabel(f'\nUncertainty (σ)', fontweight='bold', fontsize=10)
        ax.set_title(f'Prediction Uncertainty: {ci} vs {cj}\n(Others @ Median)', fontsize=12, fontweight='bold', pad=20)
        
        cbar_unc = fig.colorbar(surf_unc, ax=ax, label='Prediction Uncertainty', shrink=0.6, pad=0.1)
        ax.view_init(elev=25, azim=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'uncertainty_2d_{ci}_vs_{cj}.png', dpi=150)
        plt.close()
        print(Fore.GREEN + f" ✓ Uncertainty Surface: {ci} vs {cj}")
    
    # ========================================================================
    # 3D VISUALIZATIONS (Intelligente Faktor-Handling)
    # ========================================================================

    if len(factor_cols) >= 3:
        print(Fore.MAGENTA + "\n=== 3D VISUALISIERUNGEN ===")
    
        # Scientific Multi-Panel (nur erste 3 Faktoren)
        visualize_3d_scientific_multipanel(factor_cols[:3], bounds[:3], strategy, df, target_col, OUTPUT_DIR)
    
        # Optimization Landscape (alle Kombinationen, falls > 3 Faktoren)
        visualize_3d_optimization_landscape_universal(factor_cols, bounds, strategy, df, target_col, top_conditions, OUTPUT_DIR)
    
        # ✨ 3D CONTOUR PANELS
        if len(factor_cols) == 3:
            # Genau 3 Faktoren → direkt 3x3 Panels generieren
            print(Fore.CYAN + "\n → 3D Contour Panels (3 Faktoren)...")
        
            global_min, global_max = compute_global_mu_range_fixed(
                strategy, factor_cols, bounds, df, target_col, factor_cols, bounds
                )
        
            # Version 1: Einheitliche Colorbar
            visualize_3d_contour_panels_unified_colorbar(
                factor_cols, bounds, strategy, df, target_col, OUTPUT_DIR,
                global_min=global_min, global_max=global_max
            )
        
            # Version 2: Individuelle Colorbars
            visualize_3d_contour_panels_individual_new(
                factor_cols, bounds, strategy, df, target_col, OUTPUT_DIR
            )
    
        else:
            # > 3 Faktoren → Feste Slices-Strategie
            print(Fore.CYAN + f"\n → 3D Contour Panels mit FESTEN Slices ({len(factor_cols)} Faktoren)...")
            visualize_3d_contour_panels_fixed_slices(factor_cols, bounds, strategy, df, target_col, OUTPUT_DIR)




        
    
    # ========================================================================
    # FINISH
    # ========================================================================
    
    elapsed = time.time() - start_time
    print(Fore.CYAN + f"\n⏱️ Gesamtzeit: {elapsed:.1f}s")
    print(Fore.CYAN + "\n📁 Alle Plots / HTMLs gespeichert in:")
    print(Fore.CYAN + str(OUTPUT_DIR))
    print(Fore.GREEN + "\n✨ Generierte Visualisierungen:")
    print(Fore.GREEN + "  • fit_pred_vs_true.png - Modellgüte")
    print(Fore.GREEN + "  • fit_residuals_hist.png - Residuen")
    print(Fore.GREEN + "  • slice_1d_*.png - 1D Schnitte")
    print(Fore.GREEN + "  • contour_*.png - 2D Kontur-Heatmaps")
    print(Fore.GREEN + "  • surface_2d_*.png - 3D Oberflächenplots (Vorhersagen)")
    print(Fore.GREEN + "  • uncertainty_2d_*.png - 3D Unsicherheitsplots")
    if len(factor_cols) >= 3:
        print(Fore.GREEN + "  • 3d_optimization_landscape.html - Interaktive 3D Isosurface")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    visualize_bo(verbose=verbose_default)
    


