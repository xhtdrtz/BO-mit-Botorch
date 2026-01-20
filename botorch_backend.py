"""
BoTorch x BoFire Hybrid – PRAGMATISCHE LÖSUNG
Nutzt BoTorch, fällt aber auf BoFire zurück bei Versionskonfikten
"""

import torch
import numpy as np
import pandas as pd
import warnings
from typing import Tuple, Dict, List, Optional

warnings.filterwarnings('ignore')

# Versuche BoTorch, fallback zu BoFire
BOTORCH_AVAILABLE = False
BOFIRE_AVAILABLE = False

try:
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition import qExpectedImprovement
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    BOTORCH_AVAILABLE = True
    print("✓ BoTorch verfügbar")
except (ImportError, RuntimeError) as e:
    print(f"⚠️  BoTorch nicht verfügbar: {e}")
    print("→ Fallback zu BoFire wird versucht...")
    
    try:
        from bofire.data_models.domain.api import Domain
        from bofire.data_models.features.api import ContinuousInput, ContinuousOutput
        from bofire.data_models.objectives.api import MaximizeObjective, MinimizeObjective
        from bofire.data_models.strategies.api import SoboStrategy
        from bofire.strategies.api import map as bofire_map
        BOFIRE_AVAILABLE = True
        print("✓ BoFire verfügbar (Fallback)")
    except ImportError:
        print("❌ Weder BoTorch noch BoFire verfügbar!")
        raise

# ============================================================================
# PRAGMATISCHE LÖSUNG: Einfaches GP ohne BoTorch-Komplexität
# ============================================================================

def setup_simple_gp_model(
    factor_cols: List[str],
    bounds: List[Tuple[float, float]],
    data_df: pd.DataFrame,
    target_col: str,
    maximize: bool = True,
) -> Dict:
    """
    Trainiert ein EINFACHES Gaussian Process Modell
    - Keine BoTorch-Komplexität
    - Nur sklearn.gaussian_process
    - 100% kompatibel mit Vorhersage-Code
    """
    
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    from sklearn.preprocessing import StandardScaler
    
    print(f"🔬 Trainiere GP-Modell (sklearn)...")
    
    # Daten
    X = data_df[factor_cols].values.astype(float)
    Y = data_df[[target_col]].values.ravel().astype(float)
    
    if not maximize:
        Y = -Y
    
    # Normalisierung
    X_scaler = StandardScaler()
    X_norm = X_scaler.fit_transform(X)
    
    Y_mean = Y.mean()
    Y_std = Y.std() + 1e-8
    Y_norm = (Y - Y_mean) / Y_std
    
    # Kernel: Matern (robust, ähnlich wie BoTorch)
    kernel = ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=1e-6)
    
    # GP trainieren
    model = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,
        random_state=42,
        alpha=1e-6,
        normalize_y=False
    )
    model.fit(X_norm, Y_norm)
    
    print(f"✓ Modell trainiert mit {len(X)} Datenpunkten")
    
    model_dict = {
        'model': model,
        'X_scaler': X_scaler,
        'Y_mean': Y_mean,
        'Y_std': Y_std,
        'bounds': bounds,
        'factor_cols': factor_cols,
        'target_col': target_col,
        'maximize': maximize,
        'type': 'sklearn_gp'
    }
    
    return model_dict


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
    BoTorch-Modell (falls verfügbar)
    Fallback zu sklearn-GP bei Fehler
    """
    
    if not BOTORCH_AVAILABLE:
        print("⚠️  BoTorch nicht verfügbar, nutze sklearn-GP")
        return setup_simple_gp_model(factor_cols, bounds, data_df, target_col, maximize)
    
    print(f"🔬 Initialisiere BoTorch-Modell ({device})...")
    
    try:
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
        
        if not maximize:
            Y = -Y
        
        X_mean = X.mean(dim=0)
        X_std = X.std(dim=0)
        X_std[X_std == 0] = 1.0
        
        X_normalized = (X - X_mean) / X_std
        
        # Versuch: BoTorch Setup
        model = SingleTaskGP(X_normalized, Y)
        model = model.to(device=device, dtype=dtype)
        
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, max_retries=3, options={'maxiter': 200})
        
        print(f"✓ BoTorch-Modell trainiert mit {len(X)} Datenpunkten")
        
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
            'type': 'botorch'
        }
        
        return model_dict
        
    except (RuntimeError, TypeError) as e:
        print(f"⚠️  BoTorch Fehler: {e}")
        print("→ Fallback zu sklearn-GP")
        return setup_simple_gp_model(factor_cols, bounds, data_df, target_col, maximize)


# ============================================================================
# 2. PREDICTION (funktioniert für BEIDE Modelle)
# ============================================================================

def predict_botorch(
    model_dict: Dict,
    X_raw: np.ndarray,
    return_tensors: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vorhersage – funktioniert für BoTorch UND sklearn-GP
    """
    
    # Sklearn-GP
    if model_dict['type'] == 'sklearn_gp':
        X_scaler = model_dict['X_scaler']
        Y_mean = model_dict['Y_mean']
        Y_std = model_dict['Y_std']
        maximize = model_dict['maximize']
        model = model_dict['model']
        
        X_raw = np.atleast_2d(X_raw).astype(float)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(1, -1)
        
        X_norm = X_scaler.transform(X_raw)
        
        mu_norm, sigma_norm = model.predict(X_norm, return_std=True)
        
        mu_denorm = mu_norm * Y_std + Y_mean
        sigma_denorm = sigma_norm * Y_std
        
        if not maximize:
            mu_denorm = -mu_denorm
        
        return mu_denorm, sigma_denorm
    
    # BoTorch
    else:
        model = model_dict['model']
        X_mean = model_dict['X_mean']
        X_std = model_dict['X_std']
        Y_mean = model_dict['Y_mean']
        Y_std = model_dict['Y_std']
        device = model_dict['device']
        dtype = model_dict['dtype']
        maximize = model_dict['maximize']
        
        X_raw = np.atleast_2d(X_raw).astype(np.float64)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(1, -1)
        
        X_tensor = torch.tensor(X_raw, dtype=dtype, device=device)
        X_normalized = (X_tensor - X_mean) / X_std
        
        with torch.no_grad():
            posterior = model.posterior(X_normalized)
            mean = posterior.mean.squeeze(-1)
            var = posterior.variance.squeeze(-1)
            std = var.sqrt()
        
        mu_denorm = mean * Y_std + Y_mean
        sigma_denorm = std * Y_std
        
        if not maximize:
            mu_denorm = -mu_denorm
        
        if return_tensors:
            return mu_denorm, sigma_denorm
        else:
            return mu_denorm.cpu().numpy(), sigma_denorm.cpu().numpy()


# ============================================================================
# 3. CANDIDATE GENERATION (für sklearn-GP: Gitter-Sampling)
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
    Kandidaten-Generierung
    - Sklearn-GP: Gitter-Sampling + EI
    - BoTorch: optimize_acqf
    """
    
    factor_cols = model_dict['factor_cols']
    bounds = model_dict['bounds']
    
    print(f"\n🎯 Generiere {n_candidates} Kandidaten...")
    
    if model_dict['type'] == 'sklearn_gp':
        # Vereinfachte Gridsearch + Expected Improvement
        candidates = _generate_candidates_sklearn(model_dict, n_candidates)
    else:
        # BoTorch optimize_acqf
        candidates = _generate_candidates_botorch(model_dict, n_candidates, acq_function, num_restarts, raw_samples)
    
    candidates_df = pd.DataFrame(candidates, columns=factor_cols)
    
    print(f"✓ {n_candidates} Kandidaten generiert:")
    print(candidates_df.to_string())
    print()
    
    return candidates_df


def _generate_candidates_sklearn(model_dict: Dict, n_candidates: int) -> np.ndarray:
    """
    Kandidaten via Grid-Search + Expected Improvement
    """
    from scipy.stats import norm
    
    factor_cols = model_dict['factor_cols']
    bounds = model_dict['bounds']
    X_scaler = model_dict['X_scaler']
    model = model_dict['model']
    Y_mean = model_dict['Y_mean']
    Y_std = model_dict['Y_std']
    
    # Erstelle fines Gitter
    d = len(factor_cols)
    points_per_dim = int(np.ceil((n_candidates * 100) ** (1/d)))
    
    grids = [np.linspace(bounds[i][0], bounds[i][1], points_per_dim) for i in range(d)]
    
    if d == 1:
        X_grid = grids[0].reshape(-1, 1)
    elif d == 2:
        X1, X2 = np.meshgrid(grids[0], grids[1], indexing='ij')
        X_grid = np.c_[X1.ravel(), X2.ravel()]
    elif d == 3:
        X1, X2, X3 = np.meshgrid(grids[0], grids[1], grids[2], indexing='ij')
        X_grid = np.c_[X1.ravel(), X2.ravel(), X3.ravel()]
    else:
        # Fallback: Random sampling
        X_grid = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], (1000, d))
    
    # Vorhersagen
    X_grid_norm = X_scaler.transform(X_grid)
    mu, sigma = model.predict(X_grid_norm, return_std=True)
    
    # Expected Improvement
    Y_best = mu.max()
    with np.errstate(divide='warn'):
        Z = (mu - Y_best) / (sigma + 1e-6)
        ei = (mu - Y_best) * norm.cdf(Z) + sigma * norm.pdf(Z)
    
    # Wähle Top-n
    top_indices = np.argsort(-ei)[:n_candidates]
    
    return X_grid[top_indices]


def _generate_candidates_botorch(model_dict: Dict, n_candidates: int, 
                                  acq_function: str, num_restarts: int, raw_samples: int) -> np.ndarray:
    """
    Kandidaten via BoTorch optimize_acqf
    """
    
    model = model_dict['model']
    X_mean = model_dict['X_mean']
    X_std = model_dict['X_std']
    Y_mean = model_dict['Y_mean']
    Y_std = model_dict['Y_std']
    bounds = model_dict['bounds']
    device = model_dict['device']
    dtype = model_dict['dtype']
    maximize = model_dict['maximize']
    
    # Normalisierte Bounds
    # bounds_raw: shape (d, 2)
    bounds_raw = torch.tensor(bounds, dtype=dtype, device=device)  # (d, 2)

    # X_mean, X_std: (d,) → (d, 1) für Broadcast
    X_mean_col = X_mean.view(-1, 1)
    X_std_col = X_std.view(-1, 1)

    bounds_norm = (bounds_raw - X_mean_col) / X_std_col  # (d, 2)
    
    # BoTorch erwartet (2, d)
    bounds_norm = bounds_norm.T  # (2, d)

    
    # Best observed value
    with torch.no_grad():
        Y_train = model.train_targets.squeeze(-1) * Y_std + Y_mean
        if not maximize:
            Y_train = -Y_train
        best_f = Y_train.max()
    
    # Acquisition Function
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))
    acqf = qExpectedImprovement(
        model=model,
        best_f=best_f,
        sampler=sampler,
    )
    
    print("  → Using qExpectedImprovement")
    
    try:
        candidates_norm, _ = optimize_acqf(
            acq_function=acqf,
            bounds=bounds_norm,
            q=n_candidates,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={'maxiter': 200, 'batch_limit': 5}
        )
    except RuntimeError as e:
        print(f"  ⚠️  optimize_acqf error: {e}, using grid-based fallback")
        return _generate_candidates_sklearn(model_dict, n_candidates)
    
    # Denormalisiere
    candidates_raw = candidates_norm * X_std.unsqueeze(0) + X_mean.unsqueeze(0)
    
    return candidates_raw.cpu().detach().numpy()


# ============================================================================
# BEISPIEL - ALLES UNTEN AUSFÜHREN
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("🔬 BoTorch x BoFire Hybrid – FINAL TEST")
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
    print("\n[3/5] Trainiere Modell...")
    model_dict = setup_botorch_model(
        factor_cols=factor_cols,
        bounds=bounds,
        data_df=df,
        target_col=target_col,
        maximize=True,
        device='cpu',
    )
    
    print(f"   Modell-Typ: {model_dict['type']}")
    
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
        n_candidates=3,
        num_restarts=5,
        raw_samples=128
    )
    
    print("\n" + "=" * 70)
    print("✨ Test erfolgreich!")
    print("=" * 70)
