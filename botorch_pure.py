"""
BoTorch Backend – Reines BoTorch
Bayesian Optimization mit PyTorch
"""

import torch
import numpy as np
import pandas as pd
import warnings
from typing import Tuple, Dict, List, Optional

warnings.filterwarnings('ignore')

# BoTorch imports
try:
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition import qExpectedImprovement, qProbabilityOfImprovement, qUpperConfidenceBound
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    print("✓ BoTorch verfügbar")
except ImportError as e:
    print(f"❌ BoTorch nicht installiert: {e}")
    print("\nInstallation:")
    print("  pip install torch botorch gpytorch")
    raise

# ============================================================================
# 1. MODEL SETUP & TRAINING
# ============================================================================

def setup_botorch_model(
    factor_cols: List[str],
    bounds: List[Tuple[float, float]],
    data_df: pd.DataFrame,
    target_col: str,
    maximize: bool = True,
    device: str = 'cpu',
    dtype: torch.dtype = torch.float64
) -> Dict:
    """
    Initialisiert und trainiert ein BoTorch-GP-Modell.
    
    Args:
        factor_cols: Liste von Faktornamen
        bounds: Liste von (min, max) Tuples pro Faktor
        data_df: DataFrame mit Messdaten
        target_col: Name der Zielspalte
        maximize: True für Maximierung, False für Minimierung
        device: 'cpu' oder 'cuda'
        dtype: torch.float64 (Standard) oder torch.float32
    
    Returns:
        dict mit Modell und Metadaten
    """
    
    print(f"🔬 Initialisiere BoTorch-Modell ({device})...")
    
    # 1) Trainingsdaten in Tensoren konvertieren
    X = torch.tensor(
        data_df[factor_cols].values,
        dtype=dtype,
        device=device
    )
    
    Y = torch.tensor(
        data_df[[target_col]].values,
        dtype=dtype,
        device=device
    )
    
    # 2) Vorzeichen umkehren für Minimierung
    if not maximize:
        Y = -Y
    
    # 3) Normalisierung (wichtig für GP-Stabilität)
    X_mean = X.mean(dim=0)
    X_std = X.std(dim=0)
    X_std[X_std == 0] = 1.0  # Verhindere Division durch 0
    
    X_normalized = (X - X_mean) / X_std
    
    # 4) GP-Modell erstellen und trainieren
    model = SingleTaskGP(X_normalized, Y)
    model = model.to(device=device, dtype=dtype)
    
    # 5) Training via Marginal Likelihood
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, max_retries=3, options={'maxiter': 200})
    
    print(f"✓ BoTorch-Modell trainiert mit {len(X)} Datenpunkten")
    
    # 6) Speichere Metadaten
    model_dict = {
        'model': model,
        'X_mean': X_mean,
        'X_std': X_std,
        'Y_mean': Y.mean(),
        'Y_std': Y.std() + 1e-8,
        'bounds': bounds,
        'factor_cols': factor_cols,
        'target_col': target_col,
        'maximize': maximize,
        'device': device,
        'dtype': dtype,
    }
    
    return model_dict


def update_botorch_model(
    model_dict: Dict,
    new_data_df: pd.DataFrame
) -> Dict:
    """
    Updated ein Modell mit neuen Datenpunkten.
    """
    
    factor_cols = model_dict['factor_cols']
    target_col = model_dict['target_col']
    maximize = model_dict['maximize']
    device = model_dict['device']
    dtype = model_dict['dtype']
    
    print(f"🔄 Update BoTorch-Modell ({len(new_data_df)} Punkte)...")
    
    return setup_botorch_model(
        factor_cols, model_dict['bounds'], new_data_df, target_col,
        maximize=maximize, device=device, dtype=dtype
    )


# ============================================================================
# 2. PREDICTION
# ============================================================================

def predict_botorch(
    model_dict: Dict,
    X_raw: np.ndarray,
    return_tensors: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vorhersage mit BoTorch-Modell.
    
    Returns:
        (mu, sigma) – Mittelwert und Standardabweichung
    """
    
    model = model_dict['model']
    X_mean = model_dict['X_mean']
    X_std = model_dict['X_std']
    Y_mean = model_dict['Y_mean']
    Y_std = model_dict['Y_std']
    device = model_dict['device']
    dtype = model_dict['dtype']
    maximize = model_dict['maximize']
    
    # Eingabe normalisieren
    X_raw = np.atleast_2d(X_raw).astype(np.float64)
    if X_raw.ndim == 1:
        X_raw = X_raw.reshape(1, -1)
    
    # Zu Tensor konvertieren und normalisieren
    X_tensor = torch.tensor(X_raw, dtype=dtype, device=device)
    X_normalized = (X_tensor - X_mean) / X_std
    
    # Posterior berechnen
    with torch.no_grad():
        posterior = model.posterior(X_normalized)
        mean = posterior.mean.squeeze(-1)
        var = posterior.variance.squeeze(-1)
        std = var.sqrt()
    
    # Denormalisiere Y
    mu_denorm = mean * Y_std + Y_mean
    sigma_denorm = std * Y_std
    
    # Vorzeichen zurückdrehen falls Minimierung
    if not maximize:
        mu_denorm = -mu_denorm
    
    if return_tensors:
        return mu_denorm, sigma_denorm
    else:
        return mu_denorm.cpu().numpy(), sigma_denorm.cpu().numpy()


# ============================================================================
# 3. CANDIDATE GENERATION
# ============================================================================

def get_botorch_candidates(
    model_dict: Dict,
    acq_function: str = 'qEI',
    n_candidates: int = 3,
    num_restarts: int = 10,
    raw_samples: int = 256,
    **kwargs
) -> pd.DataFrame:
    """
    Generiere nächste Kandidaten mit BoTorch.
    
    Args:
        model_dict: Modell aus setup_botorch_model()
        acq_function: 'qEI', 'qPI', oder 'qUCB'
        n_candidates: Anzahl zu generierender Kandidaten
        num_restarts: Anzahl Restarts bei Optimierung
        raw_samples: Anzahl Raw-Samples für Multistart
    
    Returns:
        DataFrame mit Kandidaten
    """
    
    model = model_dict['model']
    X_mean = model_dict['X_mean']
    X_std = model_dict['X_std']
    Y_mean = model_dict['Y_mean']
    Y_std = model_dict['Y_std']
    bounds = model_dict['bounds']
    factor_cols = model_dict['factor_cols']
    device = model_dict['device']
    dtype = model_dict['dtype']
    maximize = model_dict['maximize']
    
    print(f"\n🎯 BoTorch: Generiere {n_candidates} Kandidaten ({acq_function})...")
    
    
    # 1) Normalisierte Bounds
    # bounds_raw: shape (d, 2) from list of tuples
    bounds_raw = torch.tensor(bounds, dtype=dtype, device=device)  # (d, 2)

    # Reshape for broadcasting: (d,) -> (d, 1)
    X_mean_col = X_mean.view(-1, 1)
    X_std_col = X_std.view(-1, 1)

    # Normalize: (d, 2) - (d, 1) / (d, 1) = (d, 2)
    bounds_norm = (bounds_raw - X_mean_col) / X_std_col
    
    # BoTorch expects (2, d)
    bounds_norm = bounds_norm.T  # (2, d)

    
    # 2) Best observed value (für Acquisition Function)
    with torch.no_grad():
        Y_train = model.train_targets.squeeze(-1) * Y_std + Y_mean
        if not maximize:
            Y_train = -Y_train
        best_f = Y_train.max()
    
    # 3) Wähle Acquisition Function
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))
    
    if acq_function.upper() == 'QEI':
        acqf = qExpectedImprovement(
            model=model,
            best_f=best_f,
            sampler=sampler,
            posterior_transform=None
        )
        print("  → Using qExpectedImprovement")
        
    elif acq_function.upper() == 'QPI':
        acqf = qProbabilityOfImprovement(
            model=model,
            best_f=best_f,
            sampler=sampler
        )
        print("  → Using qProbabilityOfImprovement")
        
    elif acq_function.upper() == 'QUCB':
        acqf = qUpperConfidenceBound(
            model=model,
            beta=2.576,
            sampler=sampler
        )
        print("  → Using qUpperConfidenceBound")
        
    else:
        raise ValueError(f"Unknown acq_function: {acq_function}")
    
    # 4) Optimiere Acquisition Function
    options = {
        'maxiter': 200,
        'batch_limit': 5
    }
    options.update(kwargs.get('options', {}))
    
    try:
        candidates_norm, acq_values = optimize_acqf(
            acq_function=acqf,
            bounds=bounds_norm,
            q=n_candidates,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options=options
        )
    except RuntimeError as e:
        print(f"⚠️  Optimization error: {e}")
        print("  → Fallback: Gitter-basierte Kandidaten")
        candidates_norm = _fallback_grid_candidates(bounds_norm, n_candidates)
    
    # 5) Denormalisiere Kandidaten
    candidates_raw = candidates_norm * X_std.unsqueeze(0) + X_mean.unsqueeze(0)
    candidates_np = candidates_raw.cpu().detach().numpy()
    
    # 6) Rückgabe als DataFrame
    candidates_df = pd.DataFrame(candidates_np, columns=factor_cols)
    
    print(f"✓ {n_candidates} Kandidaten generiert:")
    print(candidates_df.to_string())
    print()
    
    return candidates_df


def _fallback_grid_candidates(bounds: torch.Tensor, n_candidates: int) -> torch.Tensor:
    """
    Fallback: Generiere Kandidaten via Gitter-Sampling.
    """
    d = bounds.shape[1]
    points_per_dim = int(np.ceil(n_candidates ** (1/d)))
    
    grids = [
        torch.linspace(bounds[0, i], bounds[1, i], points_per_dim)
        for i in range(d)
    ]
    
    if d == 1:
        candidates = grids[0].unsqueeze(1)
    elif d == 2:
        X1, X2 = torch.meshgrid(grids[0], grids[1], indexing='ij')
        candidates = torch.stack([X1.ravel(), X2.ravel()], dim=1)
    else:
        candidates = torch.rand(n_candidates, d) * (bounds[1] - bounds[0]).unsqueeze(0) + bounds[0].unsqueeze(0)
    
    return candidates[:n_candidates]


# ============================================================================
# TEST / BEISPIEL
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("🔬 BoTorch – PURE BOTORCH TEST")
    print("=" * 70)
    
    # 1) Testdaten erstellen
    print("\n[1/5] Erstelle Testdaten...")
    np.random.seed(42)
    
    n_points = 20
    Pt = np.random.uniform(0.1, 2.0, n_points)
    Rh = np.random.uniform(0.1, 1.5, n_points)
    Cat = np.random.uniform(0.5, 3.0, n_points)
    
    AQY = (
        0.5 * Pt + 
        0.3 * Rh - 
        0.2 * Cat + 
        0.1 * Pt * Rh +
        np.random.normal(0, 0.05, n_points)
    )
    AQY = np.clip(AQY, 0, 1)
    
    df = pd.DataFrame({
        'Pt': Pt,
        'Rh': Rh,
        'Cat': Cat,
        'AQY': AQY
    })
    
    print(f"✓ {len(df)} Datenpunkte")
    print(df.head(3))
    
    # 2) Parameter
    print("\n[2/5] Definiere Parameter...")
    factor_cols = ['Pt', 'Rh', 'Cat']
    target_col = 'AQY'
    bounds = [(df[col].min(), df[col].max()) for col in factor_cols]
    
    print(f"Faktoren: {factor_cols}")
    print(f"Ziel: {target_col}")
    
    # 3) Modell trainieren
    print("\n[3/5] Trainiere BoTorch-Modell...")
    model_dict = setup_botorch_model(
        factor_cols=factor_cols,
        bounds=bounds,
        data_df=df,
        target_col=target_col,
        maximize=True,
        device='cpu',
    )
    
    # 4) Vorhersagen
    print("\n[4/5] Mache Vorhersagen...")
    X_test = np.array([
        [1.0, 0.8, 1.5],
        [0.5, 1.2, 2.0],
        [1.5, 0.5, 0.7],
    ])
    
    mu_pred, sigma_pred = predict_botorch(model_dict, X_test)
    
    print("Vorhersagen (µ ± σ):")
    for i, (m, s) in enumerate(zip(mu_pred, sigma_pred)):
        print(f"  Punkt {i+1}: {m:.4f} ± {s:.4f}")
    
    # 5) Kandidaten
    print("\n[5/5] Generiere Kandidaten...")
    candidates = get_botorch_candidates(
        model_dict=model_dict,
        acq_function='qEI',
        n_candidates=3,
        num_restarts=5,
        raw_samples=128
    )
    
    print("\n" + "=" * 70)
    print("✨ Test erfolgreich!")
    print("=" * 70)
