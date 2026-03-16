"""
Simulación Monte Carlo polarizada MULTI-LONGITUD DE ONDA
en cinco capas atmosféricas (0–85 km) con datos AERONET.

Longitudes de onda: 440 nm (azul), 500 nm (verde), 675 nm (rojo)
— coinciden con canales estándar AERONET.

Para cada λ se escalan:
  - Coeficientes Rayleigh:  µ_R(λ) = µ_R(550nm) × (550/λ)⁴
  - Parámetros Mie:         AOD, SSA, índice de refracción desde AERONET

Reutiliza toda la física de MC_scattering_con_absorcion.py
y la simulación MC de MC_cinco_capas.py.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend no interactivo: guarda sin mostrar ventanas
import matplotlib.pyplot as plt
import os
import sys
import copy

# ── Importar la simulación MC y plots del módulo de cinco capas ────────
from MC_cinco_capas import (
    run_monte_carlo_multilayer,
    precompute_layer_optics,
    plot_3d_trajectories_multilayer,
    plot_exit_statistics_multilayer,
    plot_absorption_by_layer,
    plot_intensity_profile_multilayer,
    plot_exit_distribution_multilayer,
    plot_polarization_maps_multilayer,
    plot_stokes_histograms_multilayer,
    plot_exit_angles_multilayer,
    plot_phase_functions,
)

# ─────────────────────────────────────────────────────────────────────
#  CONFIGURACIÓN GLOBAL DE FUENTES
# ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size"        : 14,
    "axes.titlesize"   : 20,
    "axes.labelsize"   : 14,
    "xtick.labelsize"  : 14,
    "ytick.labelsize"  : 14,
    "legend.fontsize"  : 14,
    "figure.titlesize" : 20,
    "lines.linewidth"  : 2.5,
})

# ─────────────────────────────────────────────────────────────────────
#  DIRECTORIO DE SALIDA
# ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "MC_multiwave_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN AERONET
# ═════════════════════════════════════════════════════════════════════
# Valores por defecto: sitio urbano genérico (Level 2.0 típico).
# El usuario puede reemplazarlos con datos descargados de AERONET
# usando parse_aeronet_inversion() más abajo.
#
# Referencia: Dubovik et al. (2002), Holben et al. (1998), OPAC.

AERONET_CONFIG = {
    'site_name': 'Madrid (AERONET L2.0, 15-Sep-2023)',
    # Fracción del AOD columnar asignada a cada capa con aerosoles
    'aod_fraction_layer1': 0.85,    # 85% en capa límite (0–2 km)
    'aod_fraction_layer2': 0.15,    # 15% en troposfera libre (2–6 km)

    # ── Datos por longitud de onda (nm) ────────────────────────────
    # AOD: día representativo de Madrid (40.45°N, -3.72°W, 680 m)
    #       AERONET Level 2.0 Direct Sun, 15-Sep-2023
    #       (día más cercano al promedio climatológico de 537 días)
    # SSA, n_real, n_imag: literatura para aerosol urbano continental
    #       (Dubovik et al. 2002, OPAC, Shettle & Fenn 1979)
    # r_eff: modo fino continental urbano (d'Almeida et al. 1991)
    440: {   # Azul
        'aod_column': 0.132,        # Madrid 15-Sep-2023: 0.1323
        'ssa': 0.93,                # Single Scattering Albedo (literatura)
        'n_real': 1.46,             # Índice de refracción (parte real)
        'n_imag': 0.006,            # Índice de refracción (parte imaginaria)
        'r_eff': 0.25e-6,           # Radio efectivo (m), modo fino
    },
    500: {   # Verde
        'aod_column': 0.115,        # Madrid 15-Sep-2023: 0.1153
        'ssa': 0.94,                # Interpolado entre 440 y 675
        'n_real': 1.45,
        'n_imag': 0.005,
        'r_eff': 0.25e-6,
    },
    675: {   # Rojo
        'aod_column': 0.083,        # Madrid 15-Sep-2023: 0.0831
        'ssa': 0.96,
        'n_real': 1.44,
        'n_imag': 0.004,
        'r_eff': 0.25e-6,
    },
}


# ═════════════════════════════════════════════════════════════════════
#  LONGITUDES DE ONDA
# ═════════════════════════════════════════════════════════════════════
WAVELENGTHS = {
    440: {'label': 'Azul (440 nm)',  'color': 'blue',       'color_light': '#6699FF'},
    500: {'label': 'Verde (500 nm)', 'color': 'green',      'color_light': '#66CC66'},
    675: {'label': 'Rojo (675 nm)',  'color': 'red',        'color_light': '#FF6666'},
}


# ═════════════════════════════════════════════════════════════════════
#  PARÁMETROS DE SIMULACIÓN
# ═════════════════════════════════════════════════════════════════════
Z_SOURCE       = 90000.0
XY_LIMIT       = 200000.0
X_SOURCE       = np.array([0.0])
Y_SOURCE       = np.array([0.0])
N_PHOTONS      = 200000
MAX_SCATTERS   = 500
SEED           = 0
NTHETA         = 2000
CONE_PCT       = 90          # Percentil del cono (antes 75)

# Ángulo de incidencia solar (grados)
SOLAR_ZENITH_DEG  = 30.0    # 0 = vertical (mediodía), 30 = típico trópico
SOLAR_AZIMUTH_DEG = 0.0     # 0 = desde +x, 90 = desde +y


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 1: CONSTRUCCIÓN DE CAPAS POR LONGITUD DE ONDA            ║
# ╚═══════════════════════════════════════════════════════════════════╝

# Coeficientes Rayleigh de referencia a 550 nm (en m⁻¹)
# Promediados exponencialmente con µ_R(h) = 0.0116·exp(-h/8.5) km⁻¹
_MU_RAYLEIGH_550 = {
    # capa: (z_bottom, z_top, mu_ext_550_m)
    'layer2_rayleigh': 0.009e-3,      # Troposfera libre, componente Rayleigh
    'layer3': 0.004e-3,               # Troposfera alta (6–12 km)
    'layer4': 0.000626e-3,            # Estratósfera (12–50 km)
    'layer5': 7.65e-9,                # Mesósfera (50–85 km)
}


def build_layers_for_wavelength(wavelength_nm, aeronet_cfg):
    """
    Genera la lista LAYERS para una longitud de onda específica,
    usando datos AERONET para parametrizar los aerosoles y escalando
    los coeficientes Rayleigh con la ley λ⁻⁴.

    Parámetros
    ----------
    wavelength_nm : int
        Longitud de onda en nanómetros (440, 500 o 675).
    aeronet_cfg : dict
        Diccionario con datos AERONET (ver AERONET_CONFIG).

    Retorna
    -------
    layers : list[dict]
        Lista de 5 capas con la misma estructura que LAYERS original.
    """
    wl = wavelength_nm
    wl_m = wl * 1e-9   # metros

    # Factor de escala Rayleigh: (550/λ)⁴
    rayleigh_scale = (550.0 / wl) ** 4

    # Datos AERONET para esta longitud de onda
    aero = aeronet_cfg[wl]
    f1 = aeronet_cfg['aod_fraction_layer1']
    f2 = aeronet_cfg['aod_fraction_layer2']

    # AOD → coeficiente de extinción Mie por capa
    dz1 = 2000.0    # espesor capa 1 (m)
    dz2 = 4000.0    # espesor capa 2 (m)
    mu_ext_mie_1 = (aero['aod_column'] * f1) / dz1
    mu_ext_mie_2 = (aero['aod_column'] * f2) / dz2

    # Rayleigh escalado para capa 2
    mu_R_layer2 = _MU_RAYLEIGH_550['layer2_rayleigh'] * rayleigh_scale

    # Índice de refracción complejo (promedio AERONET)
    m_complex = aero['n_real'] + aero['n_imag'] * 1j

    # ── Capa 1: Capa límite (0–2 km) — Mixta: Rayleigh + 3 especies Mie
    #
    # Composición típica urbana continental (Madrid):
    #   - Sulfatos/orgánicos modo fino (60%): r~0.15 µm, poco absorbente
    #   - Polvo mineral modo grueso   (25%): r~1.5 µm,  moderadamente absorbente
    #   - Carbono negro (hollín)      (15%): r~0.05 µm, muy absorbente
    #
    # Referencias: Dubovik et al. (2002), OPAC, d'Almeida et al. (1991)
    #
    # Rayleigh en capa límite: densidad alta → coeficiente ~0.0116 km⁻¹ a 550 nm
    mu_R_layer1 = 0.0116e-3 * rayleigh_scale   # m⁻¹
    mu_ext_total_1 = mu_R_layer1 + mu_ext_mie_1

    # SSA y n complejos por especie (varían con λ)
    # Sulfatos: casi no absorben (SSA~0.99), n~1.431j
    # Polvo:    absorción moderada (SSA~0.90-0.95), n~1.53j
    # Carbono:  absorción fuerte (SSA~0.20-0.35), n~1.75j
    sulfato_ssa   = {440: 0.99, 500: 0.99, 675: 0.99}
    polvo_ssa     = {440: 0.90, 500: 0.92, 675: 0.95}
    carbon_ssa    = {440: 0.20, 500: 0.22, 675: 0.25}

    sulfato_m = {440: 1.43, 500: 1.43, 675: 1.42}
    polvo_m   = {440: 1.53, 500: 1.53, 675: 1.53}
    carbon_m  = {440: 1.75,  500: 1.75,  675: 1.75}

    layer1 = {
        'name': 'Capa limite (0-2 km)',
        'z_bottom': 0.0,
        'z_top': 2000.0,
        'mu_ext': mu_ext_total_1,
        'mfp': 1.0 / mu_ext_total_1 if mu_ext_total_1 > 0 else 1e15,
        'scattering_type': 'mixed',
        'prob_rayleigh': mu_R_layer1 / mu_ext_total_1 if mu_ext_total_1 > 0 else 0.0,
        'ssa_rayleigh': 1.0,
        'rayleigh_delta': 0.0279,
        'mie_components': [
            {
                'name': 'Sulfatos/organicos (modo fino)',
                'fraction': 0.60,
                'ssa': sulfato_ssa[wl],
                'mie_params': {
                    'radius': 0.15e-6,
                    'wavelength': wl_m,
                    'm': sulfato_m[wl],
                },
            },
            {
                'name': 'Polvo mineral (modo grueso)',
                'fraction': 0.25,
                'ssa': polvo_ssa[wl],
                'mie_params': {
                    'radius': 1.5e-6,
                    'wavelength': wl_m,
                    'm': polvo_m[wl],
                },
            },
            {
                'name': 'Carbon negro (hollin)',
                'fraction': 0.15,
                'ssa': carbon_ssa[wl],
                'mie_params': {
                    'radius': 0.05e-6,
                    'wavelength': wl_m,
                    'm': carbon_m[wl],
                },
            },
        ],
    }

    # ── Capa 2: Troposfera libre (2–6 km) — Mixto Rayleigh + Mie
    mu_ext_total_2 = mu_R_layer2 + mu_ext_mie_2
    layer2 = {
        'name': 'Troposfera libre (2-6 km)',
        'z_bottom': 2000.0,
        'z_top': 6000.0,
        'mu_ext': mu_ext_total_2,
        'mfp': 1.0 / mu_ext_total_2 if mu_ext_total_2 > 0 else 1e15,
        'scattering_type': 'mixed',
        'prob_rayleigh': mu_R_layer2 / mu_ext_total_2 if mu_ext_total_2 > 0 else 0.5,
        'ssa_rayleigh': 1.0,
        'ssa_mie': aero['ssa'],
        'mie_params': {
            'radius': aero['r_eff'],
            'wavelength': wl_m,
            'm': m_complex,
        },
        'rayleigh_delta': 0.0279,
    }

    # ── Capa 3: Troposfera alta (6–12 km) — Solo Rayleigh
    mu3 = _MU_RAYLEIGH_550['layer3'] * rayleigh_scale
    layer3 = {
        'name': 'Troposfera alta (6-12 km)',
        'z_bottom': 6000.0,
        'z_top': 12000.0,
        'mu_ext': mu3,
        'mfp': 1.0 / mu3,
        'scattering_type': 'rayleigh',
        'ssa': 1.0,
        'rayleigh_delta': 0.0279,
    }

    # ── Capa 4: Estratósfera (12–50 km) — Solo Rayleigh
    mu4 = _MU_RAYLEIGH_550['layer4'] * rayleigh_scale
    layer4 = {
        'name': 'Estratosfera (12-50 km)',
        'z_bottom': 12000.0,
        'z_top': 50000.0,
        'mu_ext': mu4,
        'mfp': 1.0 / mu4,
        'scattering_type': 'rayleigh',
        'ssa': 1.0,
        'rayleigh_delta': 0.0279,
    }

    # ── Capa 5: Mesósfera (50–85 km) — Solo Rayleigh
    mu5 = _MU_RAYLEIGH_550['layer5'] * rayleigh_scale
    layer5 = {
        'name': 'Mesosfera (50-85 km)',
        'z_bottom': 50000.0,
        'z_top': 85000.0,
        'mu_ext': mu5,
        'mfp': 1.0 / mu5,
        'scattering_type': 'rayleigh',
        'ssa': 1.0,
        'rayleigh_delta': 0.0279,
    }

    return [layer1, layer2, layer3, layer4, layer5]


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 2: PARSER AERONET (OPCIONAL)                              ║
# ╚═══════════════════════════════════════════════════════════════════╝

def parse_aeronet_aod(filepath, wavelengths=(440, 500, 675),
                      mode='closest_to_mean', ref_wl=500):
    """
    Lee un archivo AOD Direct Sun de AERONET V3 Level 2.0 y extrae
    datos de AOD para las longitudes de onda solicitadas.

    Los valores de SSA, índice de refracción y radio efectivo se toman
    de AERONET_CONFIG (literatura) ya que los archivos Direct Sun solo
    contienen AOD.

    Parámetros
    ----------
    filepath : str
        Ruta al archivo CSV de AOD AERONET (Direct Sun).
    wavelengths : tuple
        Longitudes de onda a extraer (nm).
    mode : str
        'closest_to_mean' → selecciona el día con AOD más cercano al promedio.
        'max_aod'         → selecciona el día con mayor AOD en ref_wl.
        'mean'            → promedia todos los días válidos.
    ref_wl : int
        Longitud de onda de referencia para seleccionar el día máximo.

    Retorna
    -------
    config : dict
        Diccionario compatible con AERONET_CONFIG.

    Notas
    -----
    Formato AERONET V3 Direct Sun: 5 líneas de metadatos,
    línea 6 contiene los nombres de columna, datos desde línea 7.
    """
    import pandas as pd

    df = pd.read_csv(filepath, skiprows=5, encoding='latin-1',
                     na_values=['-999.', '-999', 'N/A'])

    site = df['AERONET_Site'].iloc[0] if 'AERONET_Site' in df.columns else 'Desconocido'
    n_days = len(df)

    if mode == 'closest_to_mean':
        import numpy as np
        # Filtrar filas con todas las longitudes de onda válidas
        cols = [f'AOD_{wl}nm' for wl in wavelengths]
        df_valid = df.dropna(subset=cols).copy()
        means = {col: df_valid[col].mean() for col in cols}
        df_valid['_dist'] = np.sqrt(sum(
            (df_valid[col] - means[col])**2 for col in cols
        ))
        idx = df_valid['_dist'].idxmin()
        row = df_valid.loc[idx]
        date_str = row['Date(dd:mm:yyyy)']
        print(f"\n  Parseando AOD AERONET: {site} — dia representativo: {date_str}")

        config = {
            'site_name': f'{site} (AERONET L2.0, {date_str})',
            'aod_fraction_layer1': 0.85,
            'aod_fraction_layer2': 0.15,
        }

        for wl in wavelengths:
            entry = {}
            col = f'AOD_{wl}nm'
            entry['aod_column'] = float(row[col])
            print(f"    AOD_{wl}nm: {entry['aod_column']:.4f} "
                  f"(media={means[col]:.4f})")

            entry['ssa'] = AERONET_CONFIG[wl]['ssa']
            entry['n_real'] = AERONET_CONFIG[wl]['n_real']
            entry['n_imag'] = AERONET_CONFIG[wl]['n_imag']
            entry['r_eff'] = AERONET_CONFIG[wl]['r_eff']
            config[wl] = entry

        ang_col = '440-675_Angstrom_Exponent'
        if ang_col in df.columns and pd.notna(row[ang_col]):
            print(f"    Angstrom 440-675: {row[ang_col]:.3f}")

    elif mode == 'max_aod':
        ref_col = f'AOD_{ref_wl}nm'
        df_valid = df[df[ref_col].notna()].copy()
        idx = df_valid[ref_col].idxmax()
        row = df_valid.loc[idx]
        date_str = row['Date(dd:mm:yyyy)']
        print(f"\n  Parseando AOD AERONET: {site} — dia max AOD: {date_str}")

        config = {
            'site_name': f'{site} (AERONET L2.0, {date_str})',
            'aod_fraction_layer1': 0.85,
            'aod_fraction_layer2': 0.15,
        }

        for wl in wavelengths:
            entry = {}
            col = f'AOD_{wl}nm'
            if col in df.columns and pd.notna(row[col]):
                entry['aod_column'] = float(row[col])
                print(f"    AOD_{wl}nm: {entry['aod_column']:.4f}")
            else:
                entry['aod_column'] = AERONET_CONFIG[wl]['aod_column']
                print(f"    Aviso: AOD_{wl}nm no disponible ese dia, "
                      f"usando valor por defecto {entry['aod_column']}")

            entry['ssa'] = AERONET_CONFIG[wl]['ssa']
            entry['n_real'] = AERONET_CONFIG[wl]['n_real']
            entry['n_imag'] = AERONET_CONFIG[wl]['n_imag']
            entry['r_eff'] = AERONET_CONFIG[wl]['r_eff']
            config[wl] = entry

        ang_col = '440-675_Angstrom_Exponent'
        if ang_col in df.columns and pd.notna(row[ang_col]):
            print(f"    Angstrom 440-675: {row[ang_col]:.3f}")

    else:  # mode == 'mean'
        config = {
            'site_name': f'{site} (AERONET L2.0, {n_days} dias)',
            'aod_fraction_layer1': 0.85,
            'aod_fraction_layer2': 0.15,
        }

        print(f"\n  Parseando AOD AERONET: {site} ({n_days} dias)")

        for wl in wavelengths:
            entry = {}
            col = f'AOD_{wl}nm'

            if col in df.columns:
                valid = df[col].dropna()
                entry['aod_column'] = float(valid.mean())
                print(f"    AOD_{wl}nm: media={valid.mean():.4f}, "
                      f"std={valid.std():.4f}, N={len(valid)}")
            else:
                entry['aod_column'] = AERONET_CONFIG[wl]['aod_column']
                print(f"    Aviso: AOD_{wl}nm no encontrada, "
                      f"usando valor por defecto {entry['aod_column']}")

            entry['ssa'] = AERONET_CONFIG[wl]['ssa']
            entry['n_real'] = AERONET_CONFIG[wl]['n_real']
            entry['n_imag'] = AERONET_CONFIG[wl]['n_imag']
            entry['r_eff'] = AERONET_CONFIG[wl]['r_eff']
            config[wl] = entry

        ang_col = '440-675_Angstrom_Exponent'
        if ang_col in df.columns:
            ang_valid = df[ang_col].dropna()
            print(f"    Angstrom 440-675: media={ang_valid.mean():.3f}")

    return config


def parse_aeronet_inversion(filepath, wavelengths=(440, 500, 675)):
    """
    Lee un archivo de inversiones AERONET Level 2.0 (ALM15 o HYB15)
    y extrae promedios de AOD, SSA, índice de refracción y radio efectivo.

    Parámetros
    ----------
    filepath : str
        Ruta al archivo CSV de inversiones AERONET.
    wavelengths : tuple
        Longitudes de onda a extraer (nm).

    Retorna
    -------
    config : dict
        Diccionario compatible con AERONET_CONFIG.

    Notas
    -----
    Formato AERONET V3 inversiones: 6 líneas de cabecera de metadatos,
    línea 7 contiene los nombres de columna.
    """
    import pandas as pd

    df = pd.read_csv(filepath, skiprows=6, encoding='latin-1',
                     na_values=['N/A', '-999.0', '-999', '-999.'])

    config = {
        'site_name': os.path.basename(filepath),
        'aod_fraction_layer1': 0.85,
        'aod_fraction_layer2': 0.15,
    }

    for wl in wavelengths:
        entry = {}

        # AOD
        col_matches = [c for c in df.columns if str(wl) in c and 'AOD' in c.upper()]
        if col_matches:
            entry['aod_column'] = float(df[col_matches[0]].dropna().mean())
        else:
            entry['aod_column'] = AERONET_CONFIG[wl]['aod_column']
            print(f"  Aviso: AOD a {wl}nm no encontrada, usando valor por defecto.")

        # SSA
        ssa_cols = [c for c in df.columns
                    if 'Single_Scattering_Albedo' in c and str(wl) in c]
        if ssa_cols:
            entry['ssa'] = float(df[ssa_cols[0]].dropna().mean())
        else:
            entry['ssa'] = AERONET_CONFIG[wl]['ssa']
            print(f"  Aviso: SSA a {wl}nm no encontrada, usando valor por defecto.")

        # Índice de refracción real
        nr_cols = [c for c in df.columns
                   if 'Refractive_Index-Real' in c and str(wl) in c]
        if nr_cols:
            entry['n_real'] = float(df[nr_cols[0]].dropna().mean())
        else:
            entry['n_real'] = AERONET_CONFIG[wl]['n_real']

        # Índice de refracción imaginario
        ni_cols = [c for c in df.columns
                   if 'Refractive_Index-Imaginary' in c and str(wl) in c]
        if ni_cols:
            entry['n_imag'] = abs(float(df[ni_cols[0]].dropna().mean()))
        else:
            entry['n_imag'] = AERONET_CONFIG[wl]['n_imag']

        # Radio efectivo (modo fino)
        reff_cols = [c for c in df.columns if 'REff-F' in c]
        if reff_cols:
            entry['r_eff'] = float(df[reff_cols[0]].dropna().mean()) * 1e-6
        else:
            entry['r_eff'] = AERONET_CONFIG[wl]['r_eff']

        config[wl] = entry

    return config


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 3: PLOTS COMPARATIVOS MULTI-LONGITUD DE ONDA             ║
# ╚═══════════════════════════════════════════════════════════════════╝

def plot_comparison_exit_stats(results_all, wavelengths, n_photons):
    """Barras agrupadas comparando estadísticas de salida para cada λ."""
    categories = ['Esp. adel\n+ Trans', 'Retro-esparcido',
                  'Lateral\n(escape XY)', 'Absorbido']
    keys = ['Esp_adel (salida frontal)', 'Esp_atras   ',
            'lateral     (escape XY)', 'absorbed    (absorbidos)']

    wl_list = sorted(wavelengths.keys())
    n_cat = len(categories)
    n_wl = len(wl_list)
    x = np.arange(n_cat)
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, wl in enumerate(wl_list):
        stats = results_all[wl]['stats']
        vals = [stats.get(k, 0) for k in keys]
        bars = ax.bar(x + i * width, vals, width,
                      color=wavelengths[wl]['color'], alpha=0.8,
                      label=wavelengths[wl]['label'],
                      edgecolor='black', linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + n_photons * 0.005,
                    f'{100*v/n_photons:.1f}%',
                    ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x + width)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Numero de fotones")
    ax.set_title("Comparacion de estadisticas de salida — Multi-longitud de onda",
                 fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_exit_stats.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Comparacion de estadisticas guardada.")


def plot_comparison_exit_angles(results_all, wavelengths, n_photons):
    """Distribución angular de fotones esp. adel y retro-esparcidos por λ.
    Excluye fotones trans (sin ningún evento de scattering)."""
    wl_list = sorted(wavelengths.keys())

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Distribucion angular de salida — Comparacion multi-λ\n"
                 "(solo esp. adel y retro-esparcidos, excluye trans)",
                 fontweight='bold')

    angle_bins = np.linspace(0, 90, 46)  # bins de 2°
    angle_centers = 0.5 * (angle_bins[:-1] + angle_bins[1:])

    for ax, (exit_key, panel_title) in zip(axes,
            [('Esp_adel', 'Esp. adel (excluye trans)'),
             ('Esp_atras', 'Retro-esparcidos')]):
        for wl in wl_list:
            dir_out = results_all[wl]['direction']
            et = results_all[wl]['exit_type']
            n_scat = results_all[wl]['n_scatter_events']
            # Excluir fotones trans (sin scattering)
            mask = (et == exit_key) & (n_scat > 0)
            if np.sum(mask) < 5:
                continue
            # Ángulo cenital de salida respecto a la vertical
            cos_z = np.abs(dir_out[mask, 2])
            cos_z = np.clip(cos_z, 0, 1)
            zenith_deg = np.degrees(np.arccos(cos_z))
            counts, _ = np.histogram(zenith_deg, bins=angle_bins)
            # Normalizar por ángulo sólido (sinθ) y total
            solid_angle = np.sin(np.radians(angle_centers)) * np.radians(
                angle_bins[1] - angle_bins[0])
            solid_angle = np.where(solid_angle > 1e-12, solid_angle, 1e-12)
            density = counts / (n_photons * solid_angle)

            col = wavelengths[wl]['color']
            lbl = wavelengths[wl]['label']
            ax.plot(angle_centers, density, 'o-', color=col,
                    markersize=3, lw=1.5, label=lbl)

        ax.set_xlabel("Angulo cenital de salida θ (°)")
        ax.set_ylabel("Fotones / esterorradian / foton incidente")
        ax.set_title(panel_title)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 90)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_exit_angles.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Comparacion de angulos de salida guardada.")


def plot_mueller_matrix_elements(results_all, wavelengths):
    """
    Grafica los 4 elementos independientes de la matriz de fase (Mueller)
    para cada especie de aerosol y Rayleigh:
      F11        — función de fase (intensidad)
      -F12/F11   — grado de polarización lineal por single scattering
      F33/F11    — correlación cruzada U
      F34/F11    — polarización circular por single scattering

    Referencia: Mishchenko et al. (2002), Hansen & Travis (1974)
    """
    wl_list = sorted(wavelengths.keys())
    ref_wl = 500  # longitud de onda de referencia para comparar especies

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Elementos de la matriz de fase (Mueller) — Aerosoles y Rayleigh\n"
        f"λ = {ref_wl} nm · Interpretacion en parametros de Stokes (I, Q, U, V)",
        fontweight='bold'
    )

    element_defs = [
        (axes[0, 0], 'I: F₁₁ (intensidad)', 'F11', True),
        (axes[0, 1], 'Q/I: −F₁₂/F₁₁ (pol. lineal)', '-F12/F11', False),
        (axes[1, 0], 'U/I: F₃₃/F₁₁ (pol. ±45°)', 'F33/F11', False),
        (axes[1, 1], 'V/I: F₃₄/F₁₁ (pol. circular)', 'F34/F11', False),
    ]

    layers = results_all[ref_wl]['layers']

    # ── Rayleigh (de cualquier capa Rayleigh pura) ─────────────────
    for layer in layers:
        if layer['scattering_type'] == 'rayleigh':
            opt_r = layer['optics']
            break
    else:
        for layer in layers:
            if layer['scattering_type'] == 'mixed':
                opt_r = layer['optics']['rayleigh']
                break

    theta_r = opt_r['theta_grid']
    M_r = opt_r['mueller_grid']  # shape (4, 4, Ntheta)
    # Normalizar theta a coseno: cos(θ) va de 1 (forward) a -1 (backward)
    cos_theta_r = np.cos(theta_r)

    # ── Recopilar todas las especies Mie ───────────────────────────
    mie_species = []  # (name, theta, mueller, color, ls)
    comp_colors = ['darkorange', 'saddlebrown', 'dimgray', 'darkviolet', 'teal']
    comp_styles = ['-', '--', ':', '-.']

    for layer in layers:
        if layer['scattering_type'] == 'mixed':
            if 'mie_components' in layer['optics']:
                for ci, comp_opt in enumerate(layer['optics']['mie_components']):
                    mie_species.append((
                        comp_opt['name'],
                        comp_opt['theta_grid'],
                        comp_opt['mueller_grid'],
                        comp_colors[ci % len(comp_colors)],
                        comp_styles[ci % len(comp_styles)],
                    ))
            else:
                opt_m = layer['optics']['mie']
                mie_species.append((
                    f"Mie — {layer['name']}",
                    opt_m['theta_grid'],
                    opt_m['mueller_grid'],
                    'darkorange', '-',
                ))
        elif layer['scattering_type'] == 'mie':
            opt_m = layer['optics']
            mie_species.append((
                f"Mie — {layer['name']}",
                opt_m['theta_grid'],
                opt_m['mueller_grid'],
                'darkorange', '-',
            ))

    # ── Graficar cada elemento ─────────────────────────────────────
    for ax, title, elem_key, use_log in element_defs:
        # Rayleigh
        F11_r = M_r[0, 0]
        safe_F11_r = np.where(np.abs(F11_r) > 1e-30, F11_r, 1e-30)
        if elem_key == 'F11':
            y_r = F11_r
        elif elem_key == '-F12/F11':
            y_r = -M_r[0, 1] / safe_F11_r
        elif elem_key == 'F33/F11':
            y_r = M_r[2, 2] / safe_F11_r
        elif elem_key == 'F34/F11':
            y_r = M_r[2, 3] / safe_F11_r

        ax.plot(cos_theta_r, y_r, color='steelblue', lw=2.0,
                label='Rayleigh (δ=0.0279)')

        # Cada especie Mie
        for name, theta_m, M_m, col, ls in mie_species:
            cos_theta_m = np.cos(theta_m)
            F11_m = M_m[0, 0]
            safe_F11_m = np.where(np.abs(F11_m) > 1e-30, F11_m, 1e-30)
            if elem_key == 'F11':
                y_m = F11_m
            elif elem_key == '-F12/F11':
                y_m = -M_m[0, 1] / safe_F11_m
            elif elem_key == 'F33/F11':
                y_m = M_m[2, 2] / safe_F11_m
            elif elem_key == 'F34/F11':
                y_m = M_m[2, 3] / safe_F11_m

            ax.plot(cos_theta_m, y_m, color=col, lw=1.5, ls=ls,
                    label=name)

        ax.set_xlabel("cos θ", fontsize=14)
        ax.set_ylabel(title, fontsize=14)
        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.legend(fontsize=10, loc='best')
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-1, 1)
        if use_log:
            ax.set_yscale('log')

    # ── Panel extra: Polarización resultante combinada ─────────────
    # DoLP = sqrt(Q² + U²) / I  y  DoCP = V / I  para single scattering
    fig_pol, ax_pol = plt.subplots(figsize=(10, 7))
    ax_pol.set_title(
        "Polarizacion resultante por single scattering\n"
        f"λ = {ref_wl} nm — DoLP = √(F₁₂² + F₃₃²)/F₁₁",
        fontweight='bold', fontsize=16,
    )

    # Rayleigh
    F11_r = M_r[0, 0]
    safe_F11_r = np.where(np.abs(F11_r) > 1e-30, F11_r, 1e-30)
    dolp_r = np.sqrt(M_r[0, 1]**2 + M_r[2, 2]**2) / safe_F11_r
    ax_pol.plot(cos_theta_r, dolp_r, color='steelblue', lw=2.0,
                label='Rayleigh (δ=0.0279)')

    for name, theta_m, M_m, col, ls in mie_species:
        cos_theta_m = np.cos(theta_m)
        F11_m = M_m[0, 0]
        safe_F11_m = np.where(np.abs(F11_m) > 1e-30, F11_m, 1e-30)
        dolp_m = np.sqrt(M_m[0, 1]**2 + M_m[2, 2]**2) / safe_F11_m
        ax_pol.plot(cos_theta_m, dolp_m, color=col, lw=1.5, ls=ls,
                    label=name)

    ax_pol.set_xlabel("cos θ", fontsize=14)
    ax_pol.set_ylabel("Grado de polarizacion (DoLP)", fontsize=14)
    ax_pol.legend(fontsize=11, loc='best')
    ax_pol.tick_params(labelsize=12)
    ax_pol.grid(True, alpha=0.3)
    ax_pol.set_xlim(-1, 1)
    ax_pol.set_ylim(0, 1.05)

    fig_pol.tight_layout()
    #fig_pol.savefig(os.path.join(OUTPUT_DIR, "mueller_polarization_resultante.png"),
    #                dpi=150, bbox_inches='tight')
    plt.close(fig_pol)
    #print("  Polarizacion resultante (DoLP) guardada.")

    plt.tight_layout()
    #plt.savefig(os.path.join(OUTPUT_DIR, "mueller_matrix_elements.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig)
    #print("  Elementos de la matriz de Mueller guardados.")

    # ── Segundo gráfico: comparación por λ para cada especie (POLAR) ──
    # Recopilar nombres de especies del primer wavelength
    species_names = []
    for layer in results_all[wl_list[0]]['layers']:
        if layer['scattering_type'] == 'mixed' and 'mie_components' in layer.get('optics', {}):
            for comp in layer['optics']['mie_components']:
                species_names.append(comp['name'])
            break
        elif layer['scattering_type'] in ('mie', 'mixed'):
            species_names.append(f"Mie — {layer['name']}")

    # Hasta 3 aerosoles + Rayleigh = 4 paneles
    panel_specs = list(species_names[:3]) + ['Rayleigh']

    # Obtener radios de cada especie de aerosol desde la capa original
    species_radii = {}
    for layer in results_all[wl_list[0]]['layers']:
        if 'mie_components' in layer:
            for comp in layer['mie_components']:
                species_radii[comp['name']] = comp['mie_params']['radius']
            break

    n_panels = min(len(panel_specs), 4)
    fig2, axes2 = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5),
                                subplot_kw={'projection': 'polar'})
    if n_panels == 1:
        axes2 = [axes2]
    fig2.suptitle(
        "F₁₁ (funcion de fase) — Comparacion multi-λ (polar 360°)",
        fontweight='bold', fontsize=18, y=1.04
    )

    for pi, spec_name in enumerate(panel_specs):
        if pi >= n_panels:
            break
        ax = axes2[pi]

        for wl in wl_list:
            col = wavelengths[wl]['color']
            lbl = wavelengths[wl]['label']
            layers_wl = results_all[wl]['layers']

            if spec_name == 'Rayleigh':
                for layer in layers_wl:
                    if layer['scattering_type'] == 'rayleigh':
                        opt = layer['optics']
                        break
                else:
                    for layer in layers_wl:
                        if layer['scattering_type'] == 'mixed':
                            opt = layer['optics']['rayleigh']
                            break
                t_f, p_f = _mirror_360(opt['theta_grid'],
                                        opt['mueller_grid'][0, 0])
                ax.plot(t_f, p_f, color=col, lw=1.5, label=lbl)
            else:
                found = False
                for layer in layers_wl:
                    if 'mie_components' in layer.get('optics', {}):
                        for comp in layer['optics']['mie_components']:
                            if comp['name'] == spec_name:
                                t_f, p_f = _mirror_360(
                                    comp['theta_grid'],
                                    comp['mueller_grid'][0, 0])
                                ax.plot(t_f, p_f, color=col, lw=1.5,
                                        label=lbl)
                                found = True
                                break
                    if found:
                        break

        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_rscale('log')
        ax.tick_params(labelsize=12)

        # Subtítulo con radio del aerosol debajo
        if spec_name in species_radii:
            r_um = species_radii[spec_name] * 1e6
            subtitle = f"{spec_name}\nr = {r_um:.2f} µm"
        else:
            subtitle = spec_name
        ax.set_title(subtitle, fontsize=14, fontweight='bold', pad=18)
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "mueller_F11_by_wavelength.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("  F11 por longitud de onda (polar) guardado.")


def _mirror_360(theta, pdf):
    """Espeja datos de [0, π] a [0, 2π] para gráficos polares de 360°."""
    return (np.concatenate([theta, 2*np.pi - theta[::-1]]),
            np.concatenate([pdf, pdf[::-1]]))


def plot_comparison_phase_functions(results_all, wavelengths):
    """Funciones de fase en coordenadas polares 360°, comparando λ por tipo de capa."""
    wl_list = sorted(wavelengths.keys())

    # Panel 1: Capa límite — múltiples aerosoles (una λ, todas las especies)
    # Panel 2: Troposfera libre — Mie por λ
    # Panel 3: Rayleigh molecular
    # Panel 4: Comparación por λ de cada especie de la capa límite

    # ── Panel de aerosoles de capa límite (por especie, λ=500 nm) ──
    ref_wl = 500
    ref_layer0 = results_all[ref_wl]['layers'][0]
    n_comps = len(ref_layer0['optics'].get('mie_components', []))

    n_panels = 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 6),
                             subplot_kw={'projection': 'polar'})
    fig.suptitle("Funciones de fase — Comparacion multi-λ (360°)",
                 fontweight='bold', fontsize=18, y=1.02)

    comp_colors = ['darkorange', 'saddlebrown', 'black']
    comp_styles = ['-', '--', ':']

    # ── Panel 0: Capa límite — por especie (ref λ) ──
    ax = axes[0]
    if 'mie_components' in ref_layer0['optics']:
        for ci, comp_opt in enumerate(ref_layer0['optics']['mie_components']):
            cname = comp_opt['name']
            t_f, p_f = _mirror_360(comp_opt['theta_grid'], comp_opt['P_grid'])
            ax.plot(t_f, p_f, color=comp_colors[ci % len(comp_colors)],
                    lw=1.5, ls=comp_styles[ci % len(comp_styles)],
                    label=cname)
    # Rayleigh
    opt_r = ref_layer0['optics']['rayleigh']
    t_r, p_r = _mirror_360(opt_r['theta_grid'], opt_r['P_grid'])
    ax.plot(t_r, p_r, color='steelblue', lw=1.0, ls='--', label='Rayleigh')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_rscale('log')
    ax.tick_params(labelsize=12)
    ax.set_title(f'Capa limite\n(λ={ref_wl} nm)',
                 fontsize=14, fontweight='bold', pad=18)
    ax.legend(loc='lower center', fontsize=9,
              bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.grid(True, alpha=0.3)

    # ── Panel 1: Troposfera libre — Mie por λ ──
    ax = axes[1]
    for wl in wl_list:
        layer1 = results_all[wl]['layers'][1]
        col = wavelengths[wl]['color']
        lbl = wavelengths[wl]['label']
        opt_m = layer1['optics']['mie']
        t_f, p_f = _mirror_360(opt_m['theta_grid'], opt_m['P_grid'])
        ax.plot(t_f, p_f, color=col, lw=1.5, label=f'Mie — {lbl}')
        if wl == wl_list[0]:
            opt_r = layer1['optics']['rayleigh']
            t_r, p_r = _mirror_360(opt_r['theta_grid'], opt_r['P_grid'])
            ax.plot(t_r, p_r, color='gray', lw=1.0, ls='--',
                    label='Rayleigh')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_rscale('log')
    ax.tick_params(labelsize=12)
    ax.set_title('Troposfera libre — Mixto',
                 fontsize=14, fontweight='bold', pad=18)
    ax.legend(loc='lower center', fontsize=9,
              bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Rayleigh molecular ──
    ax = axes[2]
    opt = results_all[wl_list[0]]['layers'][2]['optics']
    t_f, p_f = _mirror_360(opt['theta_grid'], opt['P_grid'])
    ax.plot(t_f, p_f, color='steelblue', lw=2.0,
            label='Rayleigh (δ=0.0279)')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.tick_params(labelsize=12)
    ax.set_title('Rayleigh molecular\n(no depende de λ — solo de δ)',
                 fontsize=14, fontweight='bold', pad=18)
    ax.legend(loc='lower center', fontsize=9,
              bbox_to_anchor=(0.5, -0.20), ncol=1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_phase_functions.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Comparacion de funciones de fase guardada.")


def plot_comparison_polarization(results_all, wavelengths):
    """DoLP medio vs longitud de onda para esp. adel y retro-esparcidos."""
    wl_list = sorted(wavelengths.keys())

    dolp_trans = []
    dolp_back = []
    for wl in wl_list:
        stokes_out = results_all[wl]['stokes_out']
        exit_type = results_all[wl]['exit_type']
        n_scat = results_all[wl]['n_scatter_events']

        # Esp. adel (excluye trans)
        mask_t = (exit_type == 'Esp_adel') & (n_scat > 0)
        if np.sum(mask_t) > 10:
            S = stokes_out[mask_t]
            I = np.where(np.abs(S[:, 0]) > 1e-30, S[:, 0], 1.0)
            dolp_t = np.mean(np.sqrt(S[:, 1]**2 + S[:, 2]**2) / I)
        else:
            dolp_t = 0.0
        dolp_trans.append(dolp_t)

        # Retro-esparcidos
        mask_r = exit_type == 'Esp_atras'
        if np.sum(mask_r) > 10:
            S = stokes_out[mask_r]
            I = np.where(np.abs(S[:, 0]) > 1e-30, S[:, 0], 1.0)
            dolp_r = np.mean(np.sqrt(S[:, 1]**2 + S[:, 2]**2) / I)
        else:
            dolp_r = 0.0
        dolp_back.append(dolp_r)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(wl_list, dolp_trans, 'o-', color='mediumseagreen', lw=2.5,
            markersize=10, label='Esp. adel (excluye trans)')
    ax.plot(wl_list, dolp_back, 's-', color='tomato', lw=2.5,
            markersize=10, label='Retro-esparcido')

    # Colorear fondo RGB
    ax.axvspan(400, 470, alpha=0.08, color='blue')
    ax.axvspan(470, 580, alpha=0.08, color='green')
    ax.axvspan(580, 720, alpha=0.08, color='red')

    for i, wl in enumerate(wl_list):
        ax.annotate(f'{dolp_trans[i]:.4f}', (wl, dolp_trans[i]),
                    textcoords="offset points", xytext=(0, 12),
                    ha='center', fontsize=10, color='mediumseagreen')
        ax.annotate(f'{dolp_back[i]:.4f}', (wl, dolp_back[i]),
                    textcoords="offset points", xytext=(0, -18),
                    ha='center', fontsize=10, color='tomato')

    ax.set_xlabel("Longitud de onda (nm)")
    ax.set_ylabel("DoLP medio")
    ax.set_title("Grado de polarizacion lineal vs longitud de onda",
                 fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(400, 720)

    plt.tight_layout()
    #plt.savefig(os.path.join(OUTPUT_DIR, "comparison_polarization_dolp.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig)
    #print("  Comparacion de DoLP vs wavelength guardada.")


def plot_cdf_phase_functions(results_all, wavelengths):
    """
    CDF (función de distribución acumulada) de la función de fase
    para cada especie de aerosol y Rayleigh, comparando por λ.
    """
    wl_list = sorted(wavelengths.keys())
    ref_wl = 500 if 500 in wl_list else wl_list[0]
    layers = results_all[ref_wl]['layers']

    # ── Recopilar Rayleigh ───────────────────────────────────────────
    opt_r = None
    for layer in layers:
        if layer['scattering_type'] == 'rayleigh':
            opt_r = layer['optics']
            break
    if opt_r is None:
        for layer in layers:
            if layer['scattering_type'] == 'mixed':
                opt_r = layer['optics']['rayleigh']
                break

    # ── Recopilar especies Mie ───────────────────────────────────────
    mie_species = []
    comp_colors = ['darkorange', 'saddlebrown', 'dimgray', 'darkviolet']
    comp_styles = ['-', '--', ':', '-.']

    for layer in layers:
        if layer['scattering_type'] == 'mixed':
            if 'mie_components' in layer['optics']:
                for ci, comp_opt in enumerate(layer['optics']['mie_components']):
                    mie_species.append((
                        comp_opt['name'],
                        comp_opt['theta_grid'],
                        comp_opt['cdf_grid'],
                        comp_colors[ci % len(comp_colors)],
                        comp_styles[ci % len(comp_styles)],
                    ))
            elif 'mie' in layer['optics']:
                opt_m = layer['optics']['mie']
                mie_species.append((
                    f"Mie — {layer['name']}",
                    opt_m['theta_grid'],
                    opt_m['cdf_grid'],
                    'darkorange', '-',
                ))

    # ── Gráfico 1: Todas las especies a λ de referencia ──────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_title(
        f"CDF de la funcion de fase — λ = {ref_wl} nm\n"
        f"Probabilidad acumulada de scattering hasta angulo θ",
        fontweight='bold', fontsize=16,
    )

    # Rayleigh
    if opt_r is not None:
        theta_deg = np.degrees(opt_r['theta_grid'])
        ax.plot(theta_deg, opt_r['cdf_grid'], color='steelblue', lw=2.5,
                label='Rayleigh (aire)')

    # Aerosoles
    for name, theta, cdf, col, ls in mie_species:
        ax.plot(np.degrees(theta), cdf, color=col, lw=2.0, ls=ls,
                label=name)

    ax.set_xlabel("Angulo de scattering θ (°)", fontsize=14)
    ax.set_ylabel("CDF — P(Θ ≤ θ)", fontsize=14)
    ax.legend(fontsize=11, loc='lower right')
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.02)
    ax.axhline(0.5, color='gray', lw=0.8, ls=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cdf_phase_functions.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  CDF de funciones de fase guardada.")

    # ── Gráfico 2: Comparación por λ para cada especie ───────────────
    species_names = [s[0] for s in mie_species] + ['Rayleigh (aire)']
    n_panels = len(species_names)
    fig2, axes2 = plt.subplots(1, n_panels, figsize=(6 * n_panels, 6))
    if n_panels == 1:
        axes2 = [axes2]
    fig2.suptitle(
        "CDF de la funcion de fase — Comparacion multi-λ",
        fontweight='bold', fontsize=18, y=1.02,
    )

    for pi, spec_name in enumerate(species_names):
        ax = axes2[pi]
        for wl in wl_list:
            col = wavelengths[wl]['color']
            lbl = wavelengths[wl]['label']
            layers_wl = results_all[wl]['layers']

            if spec_name == 'Rayleigh (aire)':
                for layer in layers_wl:
                    if layer['scattering_type'] == 'rayleigh':
                        opt = layer['optics']
                        break
                else:
                    for layer in layers_wl:
                        if layer['scattering_type'] == 'mixed':
                            opt = layer['optics']['rayleigh']
                            break
                ax.plot(np.degrees(opt['theta_grid']), opt['cdf_grid'],
                        color=col, lw=2.0, label=lbl)
            else:
                for layer in layers_wl:
                    if 'mie_components' in layer.get('optics', {}):
                        for comp in layer['optics']['mie_components']:
                            if comp['name'] == spec_name:
                                ax.plot(np.degrees(comp['theta_grid']),
                                        comp['cdf_grid'],
                                        color=col, lw=2.0, label=lbl)
                                break
                    elif 'mie' in layer.get('optics', {}):
                        if spec_name.startswith('Mie'):
                            opt_m = layer['optics']['mie']
                            ax.plot(np.degrees(opt_m['theta_grid']),
                                    opt_m['cdf_grid'],
                                    color=col, lw=2.0, label=lbl)

        ax.set_xlabel("θ (°)", fontsize=14)
        ax.set_ylabel("CDF — P(Θ ≤ θ)", fontsize=14)
        ax.set_title(spec_name, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 1.02)
        ax.axhline(0.5, color='gray', lw=0.8, ls=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cdf_phase_functions_by_wavelength.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("  CDF por longitud de onda guardada.")


def plot_backscatter_angular_distribution(results_all, wavelengths, n_photons):
    """
    Distribución angular de los fotones retro-esparcidos (salen hacia
    el espacio tras ser dispersados en la atmósfera).

    Genera una figura con 2 paneles:
      - Histograma cartesiano normalizado por ángulo sólido
      - Histograma 2D (θ, φ) para la λ de referencia (500 nm)
    """
    wl_list = sorted(wavelengths.keys())

    fig, (ax_cart, ax_2d) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        "Distribucion angular de fotones retro-esparcidos\n"
        "(fotones que salen hacia el espacio tras scattering en la atmosfera)",
        fontweight='bold', fontsize=16,
    )

    # ── Panel 1: Cartesiano normalizado por ángulo sólido ────────────
    angle_bins_deg = np.linspace(0, 90, 46)
    angle_centers_deg = 0.5 * (angle_bins_deg[:-1] + angle_bins_deg[1:])
    solid_angle = (np.sin(np.radians(angle_centers_deg))
                   * np.radians(angle_bins_deg[1] - angle_bins_deg[0]))
    solid_angle = np.where(solid_angle > 1e-12, solid_angle, 1e-12)

    for wl in wl_list:
        dir_out = results_all[wl]['direction']
        et = results_all[wl]['exit_type']
        n_scat = results_all[wl]['n_scatter_events']
        mask = (et == 'Esp_atras') & (n_scat > 0)
        n_back = np.sum(mask)
        if n_back < 5:
            continue
        cos_z = np.abs(dir_out[mask, 2])
        cos_z = np.clip(cos_z, 0, 1)
        zenith_deg = np.degrees(np.arccos(cos_z))
        counts, _ = np.histogram(zenith_deg, bins=angle_bins_deg)
        density = counts / (n_photons * solid_angle)

        col = wavelengths[wl]['color']
        lbl = f"{wavelengths[wl]['label']} (N={n_back})"
        ax_cart.plot(angle_centers_deg, density, 'o-', color=col,
                     markersize=3, lw=1.8, label=lbl)

    ax_cart.set_xlabel("Angulo cenital de salida θ (°)", fontsize=14)
    ax_cart.set_ylabel("Radiancia normalizada\n(fotones / sr / foton incidente)",
                       fontsize=14)
    ax_cart.set_title("Densidad por angulo solido", fontsize=15, fontweight='bold')
    ax_cart.legend(fontsize=11)
    ax_cart.tick_params(labelsize=12)
    ax_cart.grid(True, alpha=0.3)
    ax_cart.set_xlim(0, 90)

    # ── Panel 2: Histograma 2D (θ, φ) para λ de referencia ──────────
    ref_wl = 500 if 500 in wl_list else wl_list[len(wl_list) // 2]
    dir_out = results_all[ref_wl]['direction']
    et = results_all[ref_wl]['exit_type']
    n_scat = results_all[ref_wl]['n_scatter_events']
    mask = (et == 'Esp_atras') & (n_scat > 0)

    if np.sum(mask) >= 10:
        dx = dir_out[mask, 0]
        dy = dir_out[mask, 1]
        dz = dir_out[mask, 2]
        cos_z = np.abs(dz)
        cos_z = np.clip(cos_z, 0, 1)
        zenith_deg = np.degrees(np.arccos(cos_z))
        azimuth_deg = np.degrees(np.arctan2(dy, dx)) % 360

        h2d, xedges, yedges = np.histogram2d(
            azimuth_deg, zenith_deg,
            bins=[np.linspace(0, 360, 37), np.linspace(0, 90, 19)],
        )
        im = ax_2d.pcolormesh(xedges, yedges, h2d.T, cmap='hot', shading='auto')
        plt.colorbar(im, ax=ax_2d, label='Conteo de fotones')
        ax_2d.set_xlabel("Angulo azimutal φ (°)", fontsize=14)
        ax_2d.set_ylabel("Angulo cenital θ (°)", fontsize=14)
        ax_2d.set_title(f"Mapa 2D (θ, φ) — {wavelengths[ref_wl]['label']}",
                        fontsize=15, fontweight='bold')
        ax_2d.tick_params(labelsize=12)
    else:
        ax_2d.text(0.5, 0.5, "Insuficientes fotones\nretro-esparcidos",
                   ha='center', va='center', transform=ax_2d.transAxes, fontsize=14)
        ax_2d.set_title(f"Mapa 2D — {wavelengths[ref_wl]['label']}",
                        fontsize=15, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "backscatter_angular_distribution.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Distribucion angular de retro-esparcidos guardada.")


def plot_projected_exit_angles_combined(results_all, wavelengths):
    """
    Distribución angular proyectada (θ_x, θ_y) de fotones retro-esparcidos
    (plano de entrada, z=85 km) y esp. adel excluye trans (plano de salida, z=0),
    con las 3 longitudes de onda superpuestas.
    """
    wl_list = sorted(wavelengths.keys())

    cases = [
        ('Esp_atras', False, 'Retro-esparcidos (plano de entrada, z=85 km)', 'back'),
        ('Esp_adel',  True,  'Esp. adel excluye trans (plano de salida, z=0)', 'fwd_scat'),
    ]

    for exit_key, exclude_trans, case_title, fname_suffix in cases:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Distribucion angular proyectada — {case_title}\n"
            f"Comparacion multi-λ",
            fontweight='bold', fontsize=15,
        )

        for wl in wl_list:
            dir_out = results_all[wl]['direction']
            et = results_all[wl]['exit_type']
            n_scat = results_all[wl]['n_scatter_events']
            col = wavelengths[wl]['color']
            lbl = wavelengths[wl]['label']

            mask = et == exit_key
            if exclude_trans:
                mask = mask & (n_scat > 0)
            n = int(np.sum(mask))
            if n < 5:
                continue

            dx = dir_out[mask, 0]
            dy = dir_out[mask, 1]
            dz = dir_out[mask, 2]
            safe_dz = np.where(np.abs(dz) > 1e-15, np.abs(dz), 1e-15)
            theta_x = np.degrees(np.arctan(dx / safe_dz))
            theta_y = np.degrees(np.arctan(dy / safe_dz))

            ax1.hist(theta_x, bins=60, color=col, alpha=0.4,
                     edgecolor=col, linewidth=0.5, label=f'{lbl} (N={n})')
            ax1.axvline(np.mean(theta_x), color=col, lw=1.5, ls='--')

            ax2.hist(theta_y, bins=60, color=col, alpha=0.4,
                     edgecolor=col, linewidth=0.5, label=f'{lbl} (N={n})')
            ax2.axvline(np.mean(theta_y), color=col, lw=1.5, ls='--')

        ax1.set_xlabel("θ_x (°)", fontsize=14)
        ax1.set_ylabel("Numero de fotones", fontsize=14)
        ax1.set_title("Angulo en plano xz:  θ_x = arctan(d_x / |d_z|)",
                       fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel("θ_y (°)", fontsize=14)
        ax2.set_ylabel("Numero de fotones", fontsize=14)
        ax2.set_title("Angulo en plano yz:  θ_y = arctan(d_y / |d_z|)",
                       fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR,
                    f"projected_exit_angles_{fname_suffix}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Angulos proyectados ({case_title}) guardados.")


def plot_projected_exit_angles_individual(results_all, wavelengths):
    """
    Distribución angular proyectada (θ_x, θ_y) individual por longitud
    de onda, para retro-esparcidos y esp. adel (excluye trans).
    """
    wl_list = sorted(wavelengths.keys())

    cases = [
        ('Esp_atras', False, 'Retro-esparcidos', 'back'),
        ('Esp_adel',  True,  'Esp. adel (excluye trans)', 'fwd_scat'),
    ]

    for wl in wl_list:
        wl_info = wavelengths[wl]
        dir_out = results_all[wl]['direction']
        et = results_all[wl]['exit_type']
        n_scat = results_all[wl]['n_scatter_events']

        for exit_key, exclude_trans, case_title, fname_suffix in cases:
            mask = et == exit_key
            if exclude_trans:
                mask = mask & (n_scat > 0)
            n = int(np.sum(mask))
            if n < 5:
                continue

            dx = dir_out[mask, 0]
            dy = dir_out[mask, 1]
            dz = dir_out[mask, 2]
            safe_dz = np.where(np.abs(dz) > 1e-15, np.abs(dz), 1e-15)
            theta_x = np.degrees(np.arctan(dx / safe_dz))
            theta_y = np.degrees(np.arctan(dy / safe_dz))

            col = wl_info['color']
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            fig.suptitle(
                f"{case_title} — {wl_info['label']}\n"
                f"Distribucion angular proyectada ({n} fotones)",
                fontweight='bold', fontsize=15,
            )

            ax1.hist(theta_x, bins=60, color=col, alpha=0.75,
                     edgecolor='black', linewidth=0.3)
            ax1.axvline(np.mean(theta_x), color='black', lw=1.5, ls='--',
                        label=f"media = {np.mean(theta_x):.2f}°")
            ax1.set_xlabel("θ_x (°)", fontsize=14)
            ax1.set_ylabel("Numero de fotones", fontsize=14)
            ax1.set_title("Angulo en plano xz", fontsize=13, fontweight='bold')
            ax1.legend(fontsize=11)
            ax1.grid(True, alpha=0.3)

            ax2.hist(theta_y, bins=60, color=col, alpha=0.75,
                     edgecolor='black', linewidth=0.3)
            ax2.axvline(np.mean(theta_y), color='black', lw=1.5, ls='--',
                        label=f"media = {np.mean(theta_y):.2f}°")
            ax2.set_xlabel("θ_y (°)", fontsize=14)
            ax2.set_ylabel("Numero de fotones", fontsize=14)
            ax2.set_title("Angulo en plano yz", fontsize=13, fontweight='bold')
            ax2.legend(fontsize=11)
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            wl_dir = os.path.join(OUTPUT_DIR, f"{wl}nm")
            os.makedirs(wl_dir, exist_ok=True)
            plt.savefig(os.path.join(wl_dir,
                        f"projected_exit_angles_{fname_suffix}_{wl}nm.png"),
                        dpi=150, bbox_inches='tight')
            plt.close(fig)

    print("  Angulos proyectados individuales por λ guardados.")


def plot_exit_distribution_hexbin(results_all, wavelengths):
    """
    Distribución espacial XY (hexbin) de los fotones en los planos de
    entrada (retro-esparcidos, z=85 km) y salida (esp. adel, z=0).
    Un gráfico combinado con las 3λ y uno individual por λ.
    """
    wl_list = sorted(wavelengths.keys())

    # ── Gráfico combinado: una fila por λ, 3 columnas ───────────────
    # Col 0: Retro-esparcidos (entrada)
    # Col 1: Esp. adel + Trans (todos, salida)
    # Col 2: Esp. adel excluye trans (salida)
    n_wl = len(wl_list)
    fig, axes = plt.subplots(n_wl, 3, figsize=(21, 6 * n_wl))
    if n_wl == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(
        "Distribucion espacial XY de fotones en planos de entrada y salida",
        fontweight='bold', fontsize=18, y=1.01,
    )

    for row, wl in enumerate(wl_list):
        res = results_all[wl]
        paths = res['paths']
        et = res['exit_type']
        n_scat = res['n_scatter_events']
        lbl = wavelengths[wl]['label']

        # Determinar escala
        all_exit_pts = []
        for mask_t in [et == 'Esp_atras', et == 'Esp_adel']:
            idx = np.where(mask_t)[0]
            if len(idx) > 0:
                pts = np.array([np.asarray(paths[i])[-1, :2] for i in idx])
                all_exit_pts.append(pts)
        if not all_exit_pts:
            continue
        all_concat = np.vstack(all_exit_pts)
        xy_range = all_concat.max() - all_concat.min()
        if xy_range >= 0.5:
            scale, unit_lbl = 1e-3, "km"
        elif xy_range >= 5e-4:
            scale, unit_lbl = 1.0, "m"
        else:
            scale, unit_lbl = 1e6, "µm"

        configs = [
            (et == 'Esp_atras',                           f'Retro-esparcidos\n{lbl}'),
            (et == 'Esp_adel',                            f'Esp. adel + Trans\n{lbl}'),
            ((et == 'Esp_adel') & (n_scat > 0),           f'Esp. adel (excluye trans)\n{lbl}'),
        ]

        for col, (mask, title) in enumerate(configs):
            ax = axes[row, col]
            idx = np.where(mask)[0]
            n_pts = len(idx)
            if n_pts >= 5:
                pts = np.array([np.asarray(paths[i])[-1, :2] for i in idx]) * scale
                h = ax.hexbin(pts[:, 0], pts[:, 1],
                              gridsize=40, cmap='hot', mincnt=1)
                plt.colorbar(h, ax=ax, label='N fotones')
                ax.set_aspect('equal')
            else:
                ax.text(0.5, 0.5, f"Sin fotones ({n_pts})",
                        ha='center', va='center', transform=ax.transAxes)
            ax.set_xlabel(f"x ({unit_lbl})", fontsize=12)
            ax.set_ylabel(f"y ({unit_lbl})", fontsize=12)
            ax.set_title(f"{title}\n({n_pts} fotones)", fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "exit_distribution_hexbin.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Distribucion espacial hexbin guardada.")

    # ── Gráficos individuales por λ ──────────────────────────────────
    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        et = res['exit_type']
        n_scat = res['n_scatter_events']
        lbl = wavelengths[wl]['label']

        all_exit_pts = []
        for mask_t in [et == 'Esp_atras', et == 'Esp_adel']:
            idx = np.where(mask_t)[0]
            if len(idx) > 0:
                pts = np.array([np.asarray(paths[i])[-1, :2] for i in idx])
                all_exit_pts.append(pts)
        if not all_exit_pts:
            continue
        all_concat = np.vstack(all_exit_pts)
        xy_range = all_concat.max() - all_concat.min()
        if xy_range >= 0.5:
            scale, unit_lbl = 1e-3, "km"
        elif xy_range >= 5e-4:
            scale, unit_lbl = 1.0, "m"
        else:
            scale, unit_lbl = 1e6, "µm"

        fig_ind, axes_ind = plt.subplots(1, 3, figsize=(21, 6))
        fig_ind.suptitle(
            f"Distribucion espacial XY — {lbl}",
            fontweight='bold', fontsize=16,
        )

        configs = [
            (et == 'Esp_atras',                           'Retro-esparcidos'),
            (et == 'Esp_adel',                            'Esp. adel + Trans'),
            ((et == 'Esp_adel') & (n_scat > 0),           'Esp. adel (excluye trans)'),
        ]

        for col, (mask, title) in enumerate(configs):
            ax = axes_ind[col]
            idx = np.where(mask)[0]
            n_pts = len(idx)
            if n_pts >= 5:
                pts = np.array([np.asarray(paths[i])[-1, :2] for i in idx]) * scale
                h = ax.hexbin(pts[:, 0], pts[:, 1],
                              gridsize=40, cmap='hot', mincnt=1)
                plt.colorbar(h, ax=ax, label='N fotones')
                ax.set_aspect('equal')
            else:
                ax.text(0.5, 0.5, f"Sin fotones ({n_pts})",
                        ha='center', va='center', transform=ax.transAxes)
            ax.set_xlabel(f"x ({unit_lbl})", fontsize=12)
            ax.set_ylabel(f"y ({unit_lbl})", fontsize=12)
            ax.set_title(f"{title}\n({n_pts} fotones)", fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.2)

        plt.tight_layout()
        wl_dir = os.path.join(OUTPUT_DIR, f"{wl}nm")
        os.makedirs(wl_dir, exist_ok=True)
        plt.savefig(os.path.join(wl_dir, f"exit_distribution_hexbin_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_ind)

    print("  Distribuciones hexbin individuales por λ guardadas.")


def plot_comparison_absorption_by_layer(results_all, wavelengths, n_photons):
    """Absorción por capa comparando las 3 longitudes de onda."""
    wl_list = sorted(wavelengths.keys())
    ref_layers = results_all[wl_list[0]]['layers']
    layer_names = [L['name'] for L in ref_layers]
    n_layers = len(layer_names)
    n_wl = len(wl_list)

    x = np.arange(n_layers)
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 7))
    for i, wl in enumerate(wl_list):
        stats = results_all[wl]['stats']
        abs_counts = [stats.get(f"absorbed_in_{name}", 0) for name in layer_names]
        ax.bar(x + i * width, abs_counts, width,
               color=wavelengths[wl]['color'], alpha=0.8,
               label=wavelengths[wl]['label'],
               edgecolor='black', linewidth=0.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(layer_names, rotation=15, ha='right')
    ax.set_ylabel("Fotones absorbidos")
    ax.set_title("Absorcion por capa — Comparacion multi-λ", fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_absorption_by_layer.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Comparacion de absorcion por capa guardada.")


def plot_comparison_optical_depths(results_all, wavelengths):
    """Profundidad óptica por capa para cada longitud de onda."""
    wl_list = sorted(wavelengths.keys())
    ref_layers = results_all[wl_list[0]]['layers']
    layer_names = [L['name'] for L in ref_layers]
    n_layers = len(layer_names)
    n_wl = len(wl_list)

    x = np.arange(n_layers)
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 7))
    for i, wl in enumerate(wl_list):
        layers = results_all[wl]['layers']
        taus = [(L['z_top'] - L['z_bottom']) * L['mu_ext'] for L in layers]
        bars = ax.bar(x + i * width, taus, width,
                      color=wavelengths[wl]['color'], alpha=0.8,
                      label=wavelengths[wl]['label'],
                      edgecolor='black', linewidth=0.5)
        for bar, tau in zip(bars, taus):
            if tau > 0.001:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.005,
                        f'{tau:.4f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(layer_names, rotation=15, ha='right')
    ax.set_ylabel("Profundidad optica τ")
    ax.set_title("Profundidad optica por capa — Comparacion multi-λ",
                 fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "comparison_optical_depths.png"),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Comparacion de profundidades opticas guardada.")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 4: TRAYECTORIAS 3D INTERACTIVAS (HTML CON PLOTLY)         ║
# ╚═══════════════════════════════════════════════════════════════════╝

def save_3d_trajectories_html(paths, exit_type, layers, z_source,
                              max_paths_to_plot=2000, title="Monte Carlo 3D",
                              output_path="MC_trajectories_3D.html"):
    """
    Guarda trayectorias 3D como archivo HTML interactivo usando plotly.
    Se puede abrir en cualquier navegador para rotar, hacer zoom, etc.
    Las capas atmosféricas se muestran como rectángulos con bordes de color
    usando Mesh3d para garantizar visibilidad.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  AVISO: plotly no instalado. Instalar con: pip install plotly")
        print("         No se generó el archivo HTML interactivo.")
        return

    paths_show = paths[:max_paths_to_plot] if max_paths_to_plot else paths
    exit_show = exit_type[:max_paths_to_plot] if max_paths_to_plot else exit_type

    scale = 1e-3  # metros → km

    color_map = {
        'Esp_adel':  ('mediumseagreen', 'Esp. adel + Trans'),
        'Esp_atras': ('tomato',         'Retro-esparcido'),
        'lateral':   ('darkorange',     'Escape lateral'),
        'absorbed':  ('black',          'Absorbido'),
    }

    fig = go.Figure()

    # Trayectorias agrupadas por tipo de salida
    legend_added = set()
    for path, et in zip(paths_show, exit_show):
        if et not in color_map:
            continue
        col, lbl = color_map[et]
        p = np.asarray(path) * scale
        show_legend = lbl not in legend_added
        legend_added.add(lbl)
        fig.add_trace(go.Scatter3d(
            x=p[:, 0], y=p[:, 1], z=p[:, 2],
            mode='lines',
            line=dict(color=col, width=1.5),
            opacity=0.5,
            name=lbl,
            showlegend=show_legend,
            legendgroup=lbl,
        ))

    # ── Determinar extensión XY para los planos de capa ────────────
    all_pts = np.vstack(paths_show) * scale
    x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
    y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
    margin = max(1.0, (x_max - x_min) * 0.1, (y_max - y_min) * 0.1)
    x_lo, x_hi = x_min - margin, x_max + margin
    y_lo, y_hi = y_min - margin, y_max + margin

    # ── Capas atmosféricas como Mesh3d (mucho más visible que Surface) ──
    # Cada capa: un plano semitransparente en z_bottom y z_top + borde
    layer_rgba = [
        (255, 120, 120, 0.25),   # rojo suave — Capa límite
        (255, 220, 100, 0.20),   # amarillo — Troposfera libre
        (100, 180, 255, 0.15),   # azul — Troposfera alta
        (180, 130, 255, 0.12),   # violeta — Estratósfera
        (100, 255, 180, 0.10),   # menta — Mesósfera
    ]

    n_grid = 10  # resolución del plano
    for i, layer in enumerate(layers):
        r, g, b, a = layer_rgba[i % len(layer_rgba)]
        color_str = f'rgba({r},{g},{b},{a})'
        border_color = f'rgb({max(r-60,0)},{max(g-60,0)},{max(b-60,0)})'

        for z_val, suffix in [(layer['z_bottom'], 'base'),
                               (layer['z_top'], 'tope')]:
            z_km = z_val * scale

            # Plano relleno con Mesh3d (4 vértices, 2 triángulos)
            vx = [x_lo, x_hi, x_hi, x_lo]
            vy = [y_lo, y_lo, y_hi, y_hi]
            vz = [z_km, z_km, z_km, z_km]
            fig.add_trace(go.Mesh3d(
                x=vx, y=vy, z=vz,
                i=[0, 0], j=[1, 2], k=[2, 3],
                color=color_str,
                opacity=a,
                name=f"{layer['name']} ({suffix}: {z_val/1000:.0f} km)",
                showlegend=(suffix == 'base'),
                legendgroup=f"layer_{i}",
                hoverinfo='name',
                flatshading=True,
            ))

            # Borde del plano con líneas (Scatter3d)
            bx = [x_lo, x_hi, x_hi, x_lo, x_lo]
            by = [y_lo, y_lo, y_hi, y_hi, y_lo]
            bz = [z_km] * 5
            fig.add_trace(go.Scatter3d(
                x=bx, y=by, z=bz,
                mode='lines',
                line=dict(color=border_color, width=3),
                showlegend=False,
                legendgroup=f"layer_{i}",
                hoverinfo='skip',
            ))

        # Etiqueta de texto en el centro de la capa
        z_mid = ((layer['z_bottom'] + layer['z_top']) / 2) * scale
        x_mid = (x_lo + x_hi) / 2
        y_mid = (y_lo + y_hi) / 2
        fig.add_trace(go.Scatter3d(
            x=[x_mid], y=[y_mid], z=[z_mid],
            mode='text',
            text=[f"{layer['name']}"],
            textfont=dict(size=10, color=border_color),
            showlegend=False,
            legendgroup=f"layer_{i}",
            hoverinfo='skip',
        ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="x (km)",
            yaxis_title="y (km)",
            zaxis_title="z (km)",
            aspectmode='auto',
        ),
        legend=dict(font=dict(size=12)),
        width=1200,
        height=900,
    )

    fig.write_html(output_path, include_plotlyjs=True)
    print(f"  Trayectorias 3D interactivas guardadas en: {output_path}")


def _add_layer_planes(fig, layers, x_lo, x_hi, y_lo, y_hi, scale=1e-3):
    """Agrega planos de capas atmosféricas a una figura plotly 3D."""
    import plotly.graph_objects as go

    layer_rgba = [
        (255, 120, 120, 0.20),
        (255, 220, 100, 0.15),
        (100, 180, 255, 0.12),
        (180, 130, 255, 0.10),
        (100, 255, 180, 0.08),
    ]
    for i, layer in enumerate(layers):
        r, g, b, a = layer_rgba[i % len(layer_rgba)]
        color_str = f'rgba({r},{g},{b},{a})'
        border_color = f'rgb({max(r-60,0)},{max(g-60,0)},{max(b-60,0)})'
        for z_val, suffix in [(layer['z_bottom'], 'base'),
                               (layer['z_top'], 'tope')]:
            z_km = z_val * scale
            vx = [x_lo, x_hi, x_hi, x_lo]
            vy = [y_lo, y_lo, y_hi, y_hi]
            vz = [z_km] * 4
            fig.add_trace(go.Mesh3d(
                x=vx, y=vy, z=vz, i=[0, 0], j=[1, 2], k=[2, 3],
                color=color_str, opacity=a,
                name=f"{layer['name']} ({suffix}: {z_val/1000:.0f} km)",
                showlegend=(suffix == 'base'),
                legendgroup=f"layer_{i}",
                hoverinfo='name', flatshading=True,
            ))
            bx = [x_lo, x_hi, x_hi, x_lo, x_lo]
            by = [y_lo, y_lo, y_hi, y_hi, y_lo]
            bz = [z_km] * 5
            fig.add_trace(go.Scatter3d(
                x=bx, y=by, z=bz, mode='lines',
                line=dict(color=border_color, width=3),
                showlegend=False, legendgroup=f"layer_{i}",
                hoverinfo='skip',
            ))
        z_mid = ((layer['z_bottom'] + layer['z_top']) / 2) * scale
        fig.add_trace(go.Scatter3d(
            x=[(x_lo+x_hi)/2], y=[(y_lo+y_hi)/2], z=[z_mid],
            mode='text', text=[layer['name']],
            textfont=dict(size=10, color=border_color),
            showlegend=False, legendgroup=f"layer_{i}",
            hoverinfo='skip',
        ))


def save_3d_by_exit_type(paths, exit_type, layers, z_source,
                         max_paths=2000, wl_label="", wl_dir=""):
    """
    Genera 4 archivos HTML separados, uno por cada tipo de salida:
      - Esp. adel + Trans (Esp_adel)
      - Retro-esparcidos (Esp_atras)
      - Laterales (lateral)
      - Absorbidos (absorbed)
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  AVISO: plotly no instalado.")
        return

    scale = 1e-3

    exit_configs = [
        ('Esp_adel',  'Esp. adel + Trans',        'mediumseagreen', 'esp_adel_trans'),
        ('Esp_atras', 'Retro-esparcidos',   'tomato',         'backscattered'),
        ('lateral',   'Escape lateral',               'darkorange',     'lateral'),
        ('absorbed',  'Absorbidos',                   'black',          'absorbed'),
    ]

    for exit_key, exit_label, color, fname_suffix in exit_configs:
        mask = exit_type == exit_key
        n_total = int(np.sum(mask))
        if n_total == 0:
            print(f"    {exit_label}: 0 fotones — se omite HTML.")
            continue

        # Seleccionar paths de este tipo
        indices = np.where(mask)[0]
        if len(indices) > max_paths:
            rng_sel = np.random.default_rng(42)
            indices = rng_sel.choice(indices, size=max_paths, replace=False)

        fig = go.Figure()

        all_pts = []
        for pi in indices:
            p = np.asarray(paths[pi]) * scale
            all_pts.append(p)
            fig.add_trace(go.Scatter3d(
                x=p[:, 0], y=p[:, 1], z=p[:, 2],
                mode='lines',
                line=dict(color=color, width=1.5),
                opacity=0.5,
                showlegend=False,
                hoverinfo='skip',
            ))

        # Determinar extensión para capas
        if all_pts:
            pts_all = np.vstack(all_pts)
            x_min, x_max = pts_all[:, 0].min(), pts_all[:, 0].max()
            y_min, y_max = pts_all[:, 1].min(), pts_all[:, 1].max()
        else:
            x_min, x_max, y_min, y_max = -10, 10, -10, 10
        margin = max(1.0, (x_max - x_min) * 0.1, (y_max - y_min) * 0.1)
        x_lo, x_hi = x_min - margin, x_max + margin
        y_lo, y_hi = y_min - margin, y_max + margin

        _add_layer_planes(fig, layers, x_lo, x_hi, y_lo, y_hi)

        fig.update_layout(
            title=f"{exit_label} — {wl_label}  ({len(indices)}/{n_total} fotones)",
            scene=dict(
                xaxis_title="x (km)", yaxis_title="y (km)",
                zaxis_title="z (km)", aspectmode='auto',
            ),
            width=1200, height=900,
        )

        out_path = os.path.join(wl_dir, f"MC_3D_{fname_suffix}.html")
        fig.write_html(out_path, include_plotlyjs=True)
        print(f"    {exit_label}: {len(indices)}/{n_total} fotones → {fname_suffix}.html")


def save_polarization_interactive_html(paths, exit_type, stokes_out,
                                       n_scatter_events, layers,
                                       wl_label="", wl_dir=""):
    """
    Guarda figuras interactivas HTML (plotly) de DoLP y AoLP para
    fotones retro-esparcidos y esp. adel (excluye trans).
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("  AVISO: plotly no instalado — no se generaron HTMLs de polarización.")
        return

    z_bottom = layers[0]['z_bottom']
    z_top = layers[-1]['z_top']

    cases = [
        ("Retro-esparcido", "Esp_atras", z_top, "backscattered"),
        ("Esp. adel (excluye trans)", "Esp_adel_scat", z_bottom, "esp_adel"),
    ]

    for exit_label, exit_key, z_plane, fname_suffix in cases:
        if exit_key == "Esp_adel_scat":
            mask = (exit_type == 'Esp_adel') & (n_scatter_events > 0)
        else:
            mask = exit_type == exit_key

        n_exit = int(np.sum(mask))
        if n_exit < 10:
            print(f"    Polarización interactiva {exit_label}: {n_exit} fotones — se omite.")
            continue

        S = stokes_out[mask]
        I_s, Q_s, U_s, V_s = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
        safe_I = np.where(np.abs(I_s) > 1e-30, I_s, 1.0)
        dolp = np.sqrt(Q_s**2 + U_s**2) / safe_I
        aolp = 0.5 * np.arctan2(U_s, Q_s) * 180.0 / np.pi
        docp = np.abs(V_s) / safe_I

        exit_pts = np.array([p[-1, :2] for p, m in zip(paths, mask) if m])
        pts = exit_pts * 1e-3  # km

        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=(
                f"DoLP = √(Q² + U²) / I",
                f"AoLP = ½·atan2(U, Q) (°)",
                f"DoCP = |V| / I",
            ),
            horizontal_spacing=0.08,
        )

        # DoLP
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1],
            mode='markers',
            marker=dict(
                size=3, color=dolp, colorscale='Inferno',
                cmin=0, cmax=float(np.percentile(dolp, 95)),
                colorbar=dict(title="DoLP", x=0.28, len=0.8),
            ),
            text=[f"DoLP={d:.4f}<br>I={i:.4f}<br>Q={q:.4f}<br>U={u:.4f}"
                  for d, i, q, u in zip(dolp, I_s, Q_s, U_s)],
            hoverinfo='text',
            showlegend=False,
        ), row=1, col=1)

        # AoLP
        aolp_ext = max(float(np.percentile(np.abs(aolp), 97.5)), 1.0)
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1],
            mode='markers',
            marker=dict(
                size=3, color=aolp, colorscale='RdBu_r',
                cmin=-aolp_ext, cmax=aolp_ext,
                colorbar=dict(title="AoLP (°)", x=0.63, len=0.8),
            ),
            text=[f"AoLP={a:.1f}°<br>Q={q:.4f}<br>U={u:.4f}"
                  for a, q, u in zip(aolp, Q_s, U_s)],
            hoverinfo='text',
            showlegend=False,
        ), row=1, col=2)

        # DoCP
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1],
            mode='markers',
            marker=dict(
                size=3, color=docp, colorscale='Viridis',
                cmin=0, cmax=float(np.percentile(docp, 95)),
                colorbar=dict(title="DoCP", x=0.98, len=0.8),
            ),
            text=[f"DoCP={c:.4f}<br>V={v:.4f}<br>I={i:.4f}"
                  for c, v, i in zip(docp, V_s, I_s)],
            hoverinfo='text',
            showlegend=False,
        ), row=1, col=3)

        for col_i in range(1, 4):
            fig.update_xaxes(title_text="x (km)", row=1, col=col_i)
            fig.update_yaxes(title_text="y (km)", scaleanchor=f"x{col_i if col_i > 1 else ''}",
                             row=1, col=col_i)

        fig.update_layout(
            title=(f"Polarización interactiva — {exit_label} — {wl_label}<br>"
                   f"z = {z_plane*1e-3:.0f} km  ({n_exit} fotones)"),
            width=1800, height=650,
        )

        out_path = os.path.join(wl_dir, f"MC_polarization_{fname_suffix}_interactive.html")
        fig.write_html(out_path, include_plotlyjs=True)
        print(f"    Polarización interactiva ({exit_label}) → {fname_suffix}_interactive.html")


def save_stokes_maps_png(paths, exit_type, stokes_out,
                         n_scatter_events, layers,
                         wl_label="", wl_dir=""):
    """
    Genera histogramas de Q/I, U/I y V/I para
    retro-esparcidos y esparcidos hacia adelante.
    """
    cases = [
        ("Retro-esparcido (espacio)", "Esp_atras", False, "backscattered"),
        ("Transmitido (sin directos)", "Esp_adel", True,  "transmitted_scat"),
    ]

    stk_labels = ['Q / I', 'U / I', 'V / I']
    stk_colors = ['#4477AA', '#EE7733', '#228833']

    for exit_label, exit_key, exclude_direct, fname_suffix in cases:
        if exclude_direct:
            mask = (exit_type == exit_key) & (n_scatter_events > 0)
        else:
            mask = (exit_type == exit_key)

        n_exit = int(np.sum(mask))
        if n_exit < 10:
            print(f"    Stokes hist {exit_label}: {n_exit} fotones — se omite.")
            continue

        S = stokes_out[mask]
        I_s = S[:, 0]
        safe_I = np.where(np.abs(I_s) > 1e-30, I_s, 1.0)
        stk_norm = [S[:, k] / safe_I for k in [1, 2, 3]]  # Q/I, U/I, V/I

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        fig.suptitle(
            f"Componentes de Stokes — {exit_label} — {wl_label}\n"
            f"({n_exit} fotones)",
            fontweight='bold', fontsize=14,
        )

        for si, (vals, slbl, col) in enumerate(zip(stk_norm, stk_labels, stk_colors)):
            ax = axes[si]
            mean_v = float(np.mean(vals))
            median_v = float(np.median(vals))
            std_v = float(np.std(vals))

            ax.hist(vals, bins=80, color=col, alpha=0.75,
                    edgecolor='black', linewidth=0.3)
            ax.axvline(mean_v, color='red', lw=2, ls='--',
                       label=f'media = {mean_v:.4f}')
            ax.axvline(median_v, color='navy', lw=1.5, ls='-.',
                       label=f'mediana = {median_v:.4f}')
            ax.axvline(mean_v + std_v, color='gray', lw=1, ls=':',
                       label=f'std = {std_v:.4f}')
            ax.axvline(mean_v - std_v, color='gray', lw=1, ls=':')

            ax.set_xlabel(slbl, fontsize=12)
            if si == 0:
                ax.set_ylabel("Conteo", fontsize=12)
            ax.set_title(slbl, fontsize=12, fontweight='bold')
            ax.legend(fontsize=9)
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.88])
        out_pol_dir = os.path.join(wl_dir, "polarizacion")
        os.makedirs(out_pol_dir, exist_ok=True)
        plt.savefig(os.path.join(out_pol_dir,
                    f"stokes_QUV_{fname_suffix}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"    Stokes Q/I, U/I, V/I ({exit_label}) → stokes_QUV_{fname_suffix}.png")


def plot_exit_xy_fwd_vs_back(results_all, wavelengths,
                              max_points=50000,
                              output_dir="MC_multiwave_results"):
    """
    Genera un gráfico 3×2 (filas=longitudes de onda, columnas=tipo de salida)
    mostrando la distribución espacial XY de los fotones al salir de la
    atmósfera, separando esparcidos hacia adelante (sin transmitidos) y
    retro-esparcidos.
    """
    wl_list = sorted(wavelengths.keys())
    n_wl = len(wl_list)

    exit_configs = [
        ('Esp. adelante (sin trans.)', lambda et, ns: (et == 'Esp_adel') & (ns > 0)),
        ('Retro-esparcidos',           lambda et, ns: (et == 'Esp_atras')),
    ]
    n_rows = len(exit_configs)

    fig, axes = plt.subplots(n_rows, n_wl, figsize=(6 * n_wl, 5 * n_rows))
    if n_wl == 1:
        axes = axes[:, np.newaxis]

    fig.suptitle(
        "Distribucion espacial de fotones al salir de la atmosfera\n"
        "Fila 1: Esparcidos hacia adelante (sin trans. directa) · "
        "Fila 2: Retro-esparcidos",
        fontweight='bold', fontsize=14,
    )

    for wi, wl in enumerate(wl_list):
        res = results_all[wl]
        paths = res['paths']
        exit_type = res['exit_type']
        n_scat = res['n_scatter_events']
        wl_info = wavelengths[wl]
        color = wl_info['color']

        for ci, (col_label, mask_fn) in enumerate(exit_configs):
            ax = axes[ci, wi]
            mask = mask_fn(exit_type, n_scat)
            n_exit = int(np.sum(mask))

            if n_exit < 5:
                ax.text(0.5, 0.5, f"N = {n_exit}",
                        ha='center', va='center',
                        transform=ax.transAxes, fontsize=14)
                ax.set_title(f"{wl_info['label']} — {col_label}\n(N={n_exit})",
                             fontsize=11, fontweight='bold')
                continue

            # Puntos de salida
            exit_pts = np.array(
                [np.asarray(p)[-1, :2] for p, m in zip(paths, mask) if m]
            ) * 1e-3  # km

            # Sub-muestrear si hay demasiados puntos
            if len(exit_pts) > max_points:
                rng = np.random.default_rng(wl + ci * 1000)
                idx = rng.choice(len(exit_pts), size=max_points, replace=False)
                exit_pts = exit_pts[idx]

            # Centroide y radio P90
            cx = float(np.median(exit_pts[:, 0]))
            cy = float(np.median(exit_pts[:, 1]))
            dx = exit_pts[:, 0] - cx
            dy = exit_pts[:, 1] - cy
            r_from_c = np.sqrt(dx**2 + dy**2)
            r50 = float(np.percentile(r_from_c, 50))
            r90 = float(np.percentile(r_from_c, 90))

            lim = r90 * 1.4

            ax.scatter(dx, dy, s=1, alpha=0.3, color=color, rasterized=True)

            for r_val, pct, col_c, ls in [
                (r50, '50%', 'navy', '-.'),
                (r90, '90%', 'cyan', '--'),
            ]:
                circle = plt.Circle((0, 0), r_val, fill=False,
                                    color=col_c, lw=1.5, ls=ls)
                ax.add_patch(circle)
                ax.annotate(f'P{pct}  r={r_val:.2f} km',
                            xy=(r_val * 0.707, r_val * 0.707),
                            fontsize=11, color='black', fontweight='bold',
                            ha='left', va='bottom')

            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect('equal')
            ax.set_xlabel("Δx (km)", fontsize=10)
            ax.set_ylabel("Δy (km)", fontsize=10)
            ax.set_title(
                f"{wl_info['label']} — {col_label}\n"
                f"(N={n_exit}  r90={r90:.2f} km)",
                fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "exit_xy_fwd_vs_back.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Distribucion XY fwd vs back guardada en: {out_path}")


def save_3d_combined_html(results_all, wavelengths, layers_ref, z_source,
                          max_paths_per_wl=800,
                          output_path="MC_trajectories_3D_combined.html"):
    """
    Trayectorias 3D interactivas combinando TODAS las longitudes de onda
    en un solo archivo HTML. Cada λ se colorea con su color espectral.
    Incluye todos los tipos de salida (esp. adel, trans, retro-esparcidos,
    absorbidos y laterales si existen).
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  AVISO: plotly no instalado — no se generó HTML combinado.")
        return

    scale = 1e-3  # m → km
    fig = go.Figure()

    wl_list = sorted(wavelengths.keys())

    # ── Mapeo de tipo de salida a estilo de línea ──────────────────
    exit_styles = {
        'Esp_adel':  {'dash': 'solid',    'width': 1.8, 'suffix': 'Esp. adel + Trans'},
        'Esp_atras': {'dash': 'dot',      'width': 1.5, 'suffix': 'Retro-esparcido'},
        'lateral':   {'dash': 'dashdot',  'width': 1.2, 'suffix': 'Lateral'},
        'absorbed':  {'dash': 'dash',     'width': 1.0, 'suffix': 'Absorbido'},
    }

    # Colores con transparencia por λ
    wl_rgba = {
        440: 'rgba(50,50,255,{a})',     # azul
        500: 'rgba(30,180,30,{a})',     # verde
        675: 'rgba(230,40,40,{a})',     # rojo
    }

    # ── Trayectorias por longitud de onda ──────────────────────────
    all_pts_combined = []

    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        exit_type = res['exit_type']
        lbl_wl = wavelengths[wl]['label']
        rgba_tmpl = wl_rgba.get(wl, 'rgba(128,128,128,{a})')

        # Seleccionar fotones: mezcla representativa de todos los tipos
        indices_by_type = {}
        for etype in exit_styles:
            idx_et = np.where(exit_type == etype)[0]
            if len(idx_et) > 0:
                rng_sel = np.random.default_rng(wl)
                n_sel = min(len(idx_et), max(5, max_paths_per_wl // 4))
                indices_by_type[etype] = rng_sel.choice(
                    idx_et, size=n_sel, replace=False)

        legend_added = set()

        for etype, style in exit_styles.items():
            if etype not in indices_by_type:
                continue
            sel_idx = indices_by_type[etype]
            group_name = f"{lbl_wl} — {style['suffix']}"
            opacity = 0.7 if etype in ('Esp_adel', 'Esp_atras') else 0.4

            for pi in sel_idx:
                p = np.asarray(paths[pi]) * scale
                all_pts_combined.append(p)
                show_leg = group_name not in legend_added
                legend_added.add(group_name)
                fig.add_trace(go.Scatter3d(
                    x=p[:, 0], y=p[:, 1], z=p[:, 2],
                    mode='lines',
                    line=dict(
                        color=rgba_tmpl.format(a=opacity),
                        width=style['width'],
                        dash=style['dash'],
                    ),
                    name=group_name,
                    showlegend=show_leg,
                    legendgroup=group_name,
                    hovertext=f"{lbl_wl}<br>{style['suffix']}",
                    hoverinfo='text',
                ))

    # ── Capas atmosféricas ─────────────────────────────────────────
    if all_pts_combined:
        all_pts = np.vstack(all_pts_combined)
        x_min, x_max = all_pts[:, 0].min(), all_pts[:, 0].max()
        y_min, y_max = all_pts[:, 1].min(), all_pts[:, 1].max()
    else:
        x_min, x_max, y_min, y_max = -10, 10, -10, 10

    margin = max(1.0, (x_max - x_min) * 0.1, (y_max - y_min) * 0.1)
    x_lo, x_hi = x_min - margin, x_max + margin
    y_lo, y_hi = y_min - margin, y_max + margin

    layer_rgba = [
        (255, 120, 120, 0.20),
        (255, 220, 100, 0.15),
        (100, 180, 255, 0.12),
        (180, 130, 255, 0.10),
        (100, 255, 180, 0.08),
    ]

    for i, layer in enumerate(layers_ref):
        r, g, b, a = layer_rgba[i % len(layer_rgba)]
        color_str = f'rgba({r},{g},{b},{a})'
        border_color = f'rgb({max(r-60,0)},{max(g-60,0)},{max(b-60,0)})'

        for z_val, suffix in [(layer['z_bottom'], 'base'),
                               (layer['z_top'], 'tope')]:
            z_km = z_val * scale
            vx = [x_lo, x_hi, x_hi, x_lo]
            vy = [y_lo, y_lo, y_hi, y_hi]
            vz = [z_km] * 4
            fig.add_trace(go.Mesh3d(
                x=vx, y=vy, z=vz,
                i=[0, 0], j=[1, 2], k=[2, 3],
                color=color_str, opacity=a,
                name=f"{layer['name']} ({suffix}: {z_val/1000:.0f} km)",
                showlegend=(suffix == 'base'),
                legendgroup=f"layer_{i}",
                hoverinfo='name', flatshading=True,
            ))
            bx = [x_lo, x_hi, x_hi, x_lo, x_lo]
            by = [y_lo, y_lo, y_hi, y_hi, y_lo]
            bz = [z_km] * 5
            fig.add_trace(go.Scatter3d(
                x=bx, y=by, z=bz, mode='lines',
                line=dict(color=border_color, width=3),
                showlegend=False, legendgroup=f"layer_{i}",
                hoverinfo='skip',
            ))

        z_mid = ((layer['z_bottom'] + layer['z_top']) / 2) * scale
        fig.add_trace(go.Scatter3d(
            x=[(x_lo+x_hi)/2], y=[(y_lo+y_hi)/2], z=[z_mid],
            mode='text', text=[layer['name']],
            textfont=dict(size=10, color=border_color),
            showlegend=False, legendgroup=f"layer_{i}",
            hoverinfo='skip',
        ))

    fig.update_layout(
        title="Monte Carlo 3D — Todas las longitudes de onda (440, 500, 675 nm)",
        scene=dict(
            xaxis_title="x (km)",
            yaxis_title="y (km)",
            zaxis_title="z (km)",
            aspectmode='auto',
        ),
        legend=dict(
            font=dict(size=11),
            groupclick="toggleitem",
        ),
        width=1400,
        height=1000,
    )

    fig.write_html(output_path, include_plotlyjs=True)
    print(f"  Trayectorias 3D combinadas guardadas en: {output_path}")


def _compute_cone_all_layers(results_all, wavelengths, max_sample=3000,
                             exit_type_filter='Esp_adel'):
    """
    Calcula conos P{CONE_PCT} para cada longitud de onda y capa,
    usando solo los fotones del tipo de salida indicado.
    Por defecto filtra solo los esparcidos hacia adelante (Esp_adel).
    Retorna dict: cone_all[wl][li] = (z_mids, r_pct, cx, cy, areas) o None.
    """
    cone_all = {}
    for wl in sorted(wavelengths.keys()):
        res = results_all[wl]
        all_paths = res['paths']
        exit_type = res['exit_type']
        layers = res['layers']

        # Filtrar solo las trayectorias del tipo deseado
        if exit_type_filter is not None:
            mask_et = (exit_type == exit_type_filter)
            idx_filtered = np.where(mask_et)[0]
            paths = [all_paths[i] for i in idx_filtered]
        else:
            paths = all_paths

        cone_all[wl] = []
        for li, layer in enumerate(layers):
            xs, ys, zs = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 20000)
            if xs is None:
                cone_all[wl].append(None)
                continue
            z_bot_km = layer['z_bottom'] * 1e-3
            z_top_km = layer['z_top'] * 1e-3
            n_slices = max(10, int((z_top_km - z_bot_km) / 0.5))
            n_slices = min(n_slices, 50)
            result = _compute_layer_cone(xs, ys, zs, z_bot_km, z_top_km,
                                          n_slices=n_slices)
            # result = (z_mids, r_pct, cx, cy, areas)
            cone_all[wl].append(result)
    return cone_all


def _draw_cone_wireframe(ax, cone_data_per_wl, wl_list, wl_colors, n_phi=24):
    """
    Dibuja los conos P90 como wireframe semitransparente en el ax 3D.
    cone_data_per_wl: dict wl -> list of (z_mids, r_pct, cx, cy, areas) o None
    """
    phi_arr = np.linspace(0, 2 * np.pi, n_phi + 1)

    for wl in wl_list:
        color = wl_colors.get(wl, '#808080')
        layers_cone = cone_data_per_wl[wl]
        for cd in layers_cone:
            if cd is None:
                continue
            z_mids, r_pct, cx, cy, _areas = cd
            valid = np.isfinite(r_pct) & np.isfinite(cx) & np.isfinite(cy)
            if np.sum(valid) < 3:
                continue
            zv = z_mids[valid]
            rv = r_pct[valid]
            cxv = cx[valid]
            cyv = cy[valid]

            # Lineas longitudinales (a lo largo de z) cada n grados
            for phi in phi_arr[::4]:
                x_line = cxv + rv * np.cos(phi)
                y_line = cyv + rv * np.sin(phi)
                ax.plot(x_line, y_line, zv, color=color, alpha=0.15,
                        lw=0.4, ls='-')

            # Anillos en algunas altitudes
            n_rings = min(6, len(zv))
            ring_idx = np.linspace(0, len(zv) - 1, n_rings, dtype=int)
            for ri in ring_idx:
                x_ring = cxv[ri] + rv[ri] * np.cos(phi_arr)
                y_ring = cyv[ri] + rv[ri] * np.sin(phi_arr)
                z_ring = np.full_like(phi_arr, zv[ri])
                ax.plot(x_ring, y_ring, z_ring, color=color, alpha=0.2,
                        lw=0.5, ls='-')


def _draw_layers_3d(ax, layers_ref, xy_range, scale=1e-3):
    """Dibuja planos semitransparentes para cada capa atmosférica."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    layer_colors = [
        (1.0, 0.47, 0.47, 0.08),
        (1.0, 0.86, 0.39, 0.06),
        (0.39, 0.71, 1.0, 0.05),
        (0.71, 0.51, 1.0, 0.04),
        (0.39, 1.0, 0.71, 0.03),
    ]
    xmin, xmax, ymin, ymax = xy_range

    for i, layer in enumerate(layers_ref):
        r, g, b, a = layer_colors[i % len(layer_colors)]
        z_bot_km = layer['z_bottom'] * scale
        z_top_km = layer['z_top'] * scale

        xx = [xmin, xmax, xmax, xmin]
        yy = [ymin, ymin, ymax, ymax]
        zz_bot = [z_bot_km] * 4
        verts = [list(zip(xx, yy, zz_bot))]
        poly = Poly3DCollection(verts, alpha=a, facecolor=(r, g, b),
                                edgecolor=(max(r-0.2, 0), max(g-0.2, 0),
                                           max(b-0.2, 0)),
                                linewidth=0.5)
        ax.add_collection3d(poly)

        z_mid = (z_bot_km + z_top_km) / 2
        ax.text((xmin+xmax)/2, ymax, z_mid, layer['name'],
                fontsize=6, ha='center', va='center', alpha=0.5)


def _get_xy_range(results_all, wl_list, scale=1e-3, n_sample=200):
    """Calcula rango XY global a partir de las primeras n_sample trayectorias."""
    all_x, all_y = [], []
    for wl in wl_list:
        for p in results_all[wl]['paths'][:n_sample]:
            pts = np.asarray(p) * scale
            all_x.extend(pts[:, 0])
            all_y.extend(pts[:, 1])
    if all_x:
        xmin, xmax = min(all_x), max(all_x)
        ymin, ymax = min(all_y), max(all_y)
        margin = max(0.5, (xmax - xmin) * 0.05)
        return (xmin - margin, xmax + margin, ymin - margin, ymax + margin)
    return (-5, 5, -5, 5)


def save_3d_combined_png(results_all, wavelengths, layers_ref, z_source,
                         n_photons_total=20, seed=42,
                         output_dir="MC_multiwave_results"):
    """
    Genera PNGs 3D estáticos con ~n_photons_total fotones y conos P90:
      - Un plot combinado con todos los tipos de salida.
      - Un plot individual por cada tipo de salida que tenga fotones.
    En todos se dibujan las capas atmosféricas y los conos P90 como wireframe.
    Los fotones se distribuyen proporcionalmente a las estadísticas reales.
    """
    import matplotlib.lines as mlines
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    scale = 1e-3  # m → km
    rng = np.random.default_rng(seed)

    wl_list = sorted(wavelengths.keys())
    n_wl = len(wl_list)

    exit_types_order = ['Esp_adel', 'Esp_atras', 'lateral', 'absorbed']
    exit_labels = {
        'Esp_adel':  'Esp. adelante + Trans.',
        'Esp_atras': 'Retro-esparcido',
        'lateral':   'Lateral',
        'absorbed':  'Absorbido',
    }
    exit_linestyles = {
        'Esp_adel':  '-',
        'Esp_atras': ':',
        'lateral':   '-.',
        'absorbed':  '--',
    }
    exit_fnames = {
        'Esp_adel':  'esp_adelante',
        'Esp_atras': 'retro_esparcido',
        'lateral':   'lateral',
        'absorbed':  'absorbido',
    }

    wl_colors = {
        440: '#3232FF',
        500: '#1EB41E',
        675: '#E62828',
    }

    # ── Pre-calcular conos P90 ──────────────────────────────────────
    cone_all = _compute_cone_all_layers(results_all, wavelengths)

    # ── Rango XY global ─────────────────────────────────────────────
    xy_range = _get_xy_range(results_all, wl_list, scale)

    # ── Pre-seleccionar fotones por (wl, exit_type) ─────────────────
    # Repartir equitativamente entre wavelengths
    n_per_wl_base = n_photons_total // n_wl
    n_extra = n_photons_total % n_wl
    n_per_wl = {}
    for i, wl in enumerate(wl_list):
        n_per_wl[wl] = n_per_wl_base + (1 if i < n_extra else 0)

    # selected[wl][etype] = array de índices seleccionados
    selected = {}
    for wl in wl_list:
        res = results_all[wl]
        exit_type = res['exit_type']
        n_target_wl = n_per_wl[wl]

        counts = {}
        indices = {}
        total_wl = 0
        for etype in exit_types_order:
            idx = np.where(exit_type == etype)[0]
            counts[etype] = len(idx)
            indices[etype] = idx
            total_wl += len(idx)

        selected[wl] = {}
        if total_wl == 0:
            continue

        # Distribuir proporcionalmente
        assigned_types = [et for et in exit_types_order if counts[et] > 0]
        raw = {et: (counts[et] / total_wl) * n_target_wl for et in assigned_types}
        n_assigned = {et: int(raw[et]) for et in assigned_types}
        sobrante = n_target_wl - sum(n_assigned.values())
        dec_order = sorted(assigned_types,
                           key=lambda et: raw[et] - int(raw[et]), reverse=True)
        for i in range(sobrante):
            n_assigned[dec_order[i]] += 1

        for etype in exit_types_order:
            n_sel = n_assigned.get(etype, 0)
            if n_sel == 0 or counts[etype] == 0:
                selected[wl][etype] = np.array([], dtype=int)
                continue
            selected[wl][etype] = rng.choice(
                indices[etype], size=min(n_sel, counts[etype]), replace=False)

# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 5: TRAYECTORIAS POR CAPA Y CONCENTRACION DE HACES         ║
# ╚═══════════════════════════════════════════════════════════════════╝

def _extract_segments_in_layer(path, z_bottom, z_top):
    """
    Extrae los segmentos de una trayectoria que caen dentro de [z_bottom, z_top].
    Retorna lista de arrays Nx3 (puede haber varios segmentos si el foton
    entra y sale de la capa multiples veces).
    """
    pts = np.asarray(path)
    n = len(pts)
    if n < 2:
        return []

    segments = []
    current_seg = []
    for i in range(n):
        z = pts[i, 2]
        if z_bottom <= z <= z_top:
            current_seg.append(pts[i])
        else:
            if len(current_seg) >= 2:
                segments.append(np.array(current_seg))
            current_seg = []
    if len(current_seg) >= 2:
        segments.append(np.array(current_seg))

    return segments


def plot_trajectories_per_layer(results_all, wavelengths, max_paths=500):
    """
    Genera un plot 3D (matplotlib) por cada capa, mostrando solo los
    segmentos de trayectorias que atraviesan esa capa.
    Se genera una figura por longitud de onda con 5 subplots (uno por capa).
    Tambien genera un HTML interactivo por capa usando plotly.
    """
    wl_list = sorted(wavelengths.keys())

    color_map = {
        'Esp_adel':  'mediumseagreen',
        'Esp_atras': 'tomato',
        'lateral':   'darkorange',
        'absorbed':  'black',
    }

    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        exit_type = res['exit_type']
        layers = res['layers']
        wl_info = wavelengths[wl]
        n_layers = len(layers)

        # ── Matplotlib: 5 subplots 3D en una fila ────────────────────
        fig = plt.figure(figsize=(6 * n_layers, 8))
        fig.suptitle(
            f"Trayectorias por capa — {wl_info['label']}\n"
            f"(max {max_paths} trayectorias por panel)",
            fontweight='bold', fontsize=16,
        )

        # Seleccionar subset de paths
        n_total = len(paths)
        if n_total > max_paths:
            rng = np.random.default_rng(wl)
            sel_idx = rng.choice(n_total, size=max_paths, replace=False)
        else:
            sel_idx = np.arange(n_total)

        for li, layer in enumerate(layers):
            ax = fig.add_subplot(1, n_layers, li + 1, projection='3d')
            z_bot = layer['z_bottom']
            z_top_l = layer['z_top']
            scale = 1e-3  # m -> km

            n_segs_plotted = 0
            for pi in sel_idx:
                segs = _extract_segments_in_layer(paths[pi], z_bot, z_top_l)
                col = color_map.get(exit_type[pi], 'gray')
                for seg in segs:
                    ax.plot(seg[:, 0] * scale, seg[:, 1] * scale,
                            seg[:, 2] * scale,
                            color=col, alpha=0.4, lw=0.5)
                    n_segs_plotted += 1

            ax.set_xlabel("x (km)", fontsize=9)
            ax.set_ylabel("y (km)", fontsize=9)
            ax.set_zlabel("z (km)", fontsize=9)
            ax.set_title(f"{layer['name']}\n({n_segs_plotted} segmentos)",
                         fontsize=11, fontweight='bold')
            ax.set_zlim(z_bot * scale, z_top_l * scale)
            ax.tick_params(labelsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        wl_dir = os.path.join(OUTPUT_DIR, f"{wl}nm")
        os.makedirs(wl_dir, exist_ok=True)
        #plt.savefig(os.path.join(wl_dir, f"trajectories_per_layer_{wl}nm.png"),
        #            dpi=150, bbox_inches='tight')
        plt.close(fig)

    #print("  Trayectorias por capa (matplotlib) guardadas.")

    # ── HTML interactivo por capa (plotly) — una longitud de onda ref ──
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  AVISO: plotly no instalado — no se generaron HTMLs por capa.")
        return

    ref_wl = 500 if 500 in wl_list else wl_list[0]
    res = results_all[ref_wl]
    paths = res['paths']
    exit_type = res['exit_type']
    layers = res['layers']
    wl_info = wavelengths[ref_wl]
    scale = 1e-3

    n_total = len(paths)
    max_html = min(max_paths, n_total)
    rng = np.random.default_rng(ref_wl)
    sel_idx = rng.choice(n_total, size=max_html, replace=False) if n_total > max_html else np.arange(n_total)

    plotly_colors = {
        'Esp_adel':  'rgba(60,179,113,0.5)',
        'Esp_atras': 'rgba(255,99,71,0.5)',
        'lateral':   'rgba(255,140,0,0.4)',
        'absorbed':  'rgba(0,0,0,0.4)',
    }

    for li, layer in enumerate(layers):
        z_bot = layer['z_bottom']
        z_top_l = layer['z_top']

        fig = go.Figure()
        legend_added = set()

        for pi in sel_idx:
            segs = _extract_segments_in_layer(paths[pi], z_bot, z_top_l)
            et = exit_type[pi]
            col = plotly_colors.get(et, 'rgba(128,128,128,0.4)')
            lbl = color_map_label = {
                'Esp_adel': 'Esp. adel + Trans',
                'Esp_atras': 'Retro-esparcido',
                'lateral': 'Lateral',
                'absorbed': 'Absorbido',
            }.get(et, et)

            for seg in segs:
                show_leg = lbl not in legend_added
                legend_added.add(lbl)
                fig.add_trace(go.Scatter3d(
                    x=seg[:, 0] * scale, y=seg[:, 1] * scale,
                    z=seg[:, 2] * scale,
                    mode='lines', line=dict(color=col, width=1.5),
                    name=lbl, showlegend=show_leg, legendgroup=lbl,
                    hoverinfo='skip',
                ))

        fig.update_layout(
            title=(f"Trayectorias en {layer['name']} — {wl_info['label']}<br>"
                   f"z = [{z_bot/1000:.0f}, {z_top_l/1000:.0f}] km"),
            scene=dict(
                xaxis_title="x (km)", yaxis_title="y (km)",
                zaxis_title="z (km)", aspectmode='auto',
                zaxis=dict(range=[z_bot * scale, z_top_l * scale]),
            ),
            width=1100, height=800,
        )

        wl_dir = os.path.join(OUTPUT_DIR, f"{ref_wl}nm")
        out_path = os.path.join(wl_dir, f"MC_3D_layer{li+1}_{layer['name'].split('(')[0].strip().replace(' ','_')}.html")
        fig.write_html(out_path, include_plotlyjs=True)

    print(f"  Trayectorias por capa (plotly HTML) guardadas para {wl_info['label']}.")


def plot_beam_concentration(results_all, wavelengths, n_photons):
    """
    Distribucion radial de trayectorias respecto al eje de propagacion (eje z).

    Genera:
    1. Perfil radial r = sqrt(x² + y²) en funcion de z (densidad 2D)
       para ver como se ensancha/concentra el haz al atravesar las capas.
    2. Distribucion radial a alturas fijas (cortes horizontales) mostrando
       la concentracion del haz en cada capa.
    3. Dispersion RMS del haz vs altitud.
    """
    wl_list = sorted(wavelengths.keys())

    # ── 1. Mapa de densidad r vs z (hist2d) por longitud de onda ─────
    fig_rv, axes_rv = plt.subplots(1, len(wl_list), figsize=(7 * len(wl_list), 8))
    if len(wl_list) == 1:
        axes_rv = [axes_rv]
    fig_rv.suptitle(
        "Concentracion del haz: distancia radial vs altitud\n"
        "r = √(x² + y²)  —  densidad de puntos de trayectoria",
        fontweight='bold', fontsize=16,
    )

    for wi, wl in enumerate(wl_list):
        ax = axes_rv[wi]
        res = results_all[wl]
        paths = res['paths']
        wl_info = wavelengths[wl]

        # Recopilar todos los puntos de trayectoria
        n_total = len(paths)
        max_sample = 3000
        rng = np.random.default_rng(wl + 1000)
        sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)

        all_r = []
        all_z = []
        for pi in sel:
            pts = np.asarray(paths[pi])
            r = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
            all_r.append(r)
            all_z.append(pts[:, 2])

        all_r = np.concatenate(all_r) * 1e-3  # km
        all_z = np.concatenate(all_z) * 1e-3  # km

        # Filtrar puntos validos
        valid = np.isfinite(all_r) & np.isfinite(all_z)
        all_r = all_r[valid]
        all_z = all_z[valid]

        if len(all_r) < 10:
            ax.text(0.5, 0.5, "Insuficientes datos", ha='center', va='center',
                    transform=ax.transAxes)
            continue

        # Percentil 99 para escala
        r_max = np.percentile(all_r, 99)
        r_max = max(r_max, 0.1)

        h2d = ax.hist2d(all_r, all_z, bins=[100, 100],
                        range=[[0, r_max], [0, 90]],
                        cmap='inferno', cmin=1)
        plt.colorbar(h2d[3], ax=ax, label='Conteo de puntos')

        # Lineas de frontera de capas
        layers = res['layers']
        for layer in layers:
            ax.axhline(layer['z_bottom'] * 1e-3, color='white',
                       lw=0.5, ls='--', alpha=0.5)
            ax.axhline(layer['z_top'] * 1e-3, color='white',
                       lw=0.5, ls='--', alpha=0.5)

        ax.set_xlabel("Distancia radial r (km)", fontsize=13)
        ax.set_ylabel("Altitud z (km)", fontsize=13)
        ax.set_title(wl_info['label'], fontsize=14, fontweight='bold')
        ax.tick_params(labelsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    #plt.savefig(os.path.join(OUTPUT_DIR, "beam_concentration_r_vs_z.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_rv)
    #print("  Concentracion del haz (r vs z) guardada.")

    # ── 2. Cortes horizontales: distribucion radial a alturas fijas ───
    # Alturas de corte: centro de cada capa
    ref_wl = wl_list[0]
    ref_layers = results_all[ref_wl]['layers']
    z_cuts_km = [((L['z_bottom'] + L['z_top']) / 2) * 1e-3 for L in ref_layers]
    cut_labels = [L['name'] for L in ref_layers]
    dz_tol = 0.5  # km de tolerancia para el corte

    fig_cuts, axes_cuts = plt.subplots(1, len(z_cuts_km),
                                        figsize=(5 * len(z_cuts_km), 5))
    if len(z_cuts_km) == 1:
        axes_cuts = [axes_cuts]
    fig_cuts.suptitle(
        "Distribucion radial del haz a alturas fijas (centro de cada capa)\n"
        "Comparacion multi-λ",
        fontweight='bold', fontsize=16,
    )

    for ci, (z_cut, cut_lbl) in enumerate(zip(z_cuts_km, cut_labels)):
        ax = axes_cuts[ci]
        # Tolerancia proporcional al espesor de la capa
        layer = ref_layers[ci]
        dz = (layer['z_top'] - layer['z_bottom']) * 1e-3 * 0.1  # 10% del espesor
        dz = max(dz, 0.2)

        for wl in wl_list:
            res = results_all[wl]
            paths = res['paths']
            wl_info = wavelengths[wl]

            n_total = len(paths)
            rng = np.random.default_rng(wl + 2000)
            sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)

            radii = []
            for pi in sel:
                pts = np.asarray(paths[pi])
                z_km = pts[:, 2] * 1e-3
                mask = np.abs(z_km - z_cut) < dz
                if np.any(mask):
                    r = np.sqrt(pts[mask, 0]**2 + pts[mask, 1]**2) * 1e-3
                    radii.append(r)

            if radii:
                radii = np.concatenate(radii)
                if len(radii) > 5:
                    r99 = np.percentile(radii, 99)
                    bins = np.linspace(0, max(r99, 0.01), 50)
                    ax.hist(radii, bins=bins, color=wl_info['color'],
                            alpha=0.4, edgecolor=wl_info['color'],
                            linewidth=0.5,
                            label=f"{wl_info['label']} (N={len(radii)})",
                            density=True)

        ax.set_xlabel("r (km)", fontsize=11)
        ax.set_ylabel("Densidad", fontsize=11)
        ax.set_title(f"{cut_lbl}\nz ≈ {z_cut:.1f} km", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    #plt.savefig(os.path.join(OUTPUT_DIR, "beam_radial_cuts.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_cuts)
    #print("  Cortes radiales del haz guardados.")

    # ── 3. RMS del haz vs altitud ────────────────────────────────────
    fig_rms, ax_rms = plt.subplots(figsize=(10, 7))
    ax_rms.set_title(
        "Dispersion RMS del haz vs altitud\n"
        "σ_r(z) = √⟨r²⟩  donde r = √(x² + y²)",
        fontweight='bold', fontsize=16,
    )

    z_bins_km = np.linspace(0, 85, 86)  # 1 km de resolucion
    z_centers = 0.5 * (z_bins_km[:-1] + z_bins_km[1:])

    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        wl_info = wavelengths[wl]

        n_total = len(paths)
        rng = np.random.default_rng(wl + 3000)
        sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)

        # Acumular r² por bin de z
        sum_r2 = np.zeros(len(z_centers))
        count = np.zeros(len(z_centers))

        for pi in sel:
            pts = np.asarray(paths[pi])
            z_km = pts[:, 2] * 1e-3
            r2 = (pts[:, 0]**2 + pts[:, 1]**2) * 1e-6  # km²
            bin_idx = np.digitize(z_km, z_bins_km) - 1
            valid = (bin_idx >= 0) & (bin_idx < len(z_centers))
            for bi, rv in zip(bin_idx[valid], r2[valid]):
                sum_r2[bi] += rv
                count[bi] += 1

        # RMS
        mask_valid = count > 10
        rms = np.zeros_like(z_centers)
        rms[mask_valid] = np.sqrt(sum_r2[mask_valid] / count[mask_valid])

        ax_rms.plot(rms[mask_valid], z_centers[mask_valid], '-',
                    color=wl_info['color'], lw=2.5, label=wl_info['label'])

    # Lineas de frontera de capas
    for layer in ref_layers:
        ax_rms.axhline(layer['z_bottom'] * 1e-3, color='gray',
                       lw=0.5, ls='--', alpha=0.5)
        ax_rms.axhline(layer['z_top'] * 1e-3, color='gray',
                       lw=0.5, ls='--', alpha=0.5)
        z_mid = (layer['z_bottom'] + layer['z_top']) / 2 * 1e-3
        ax_rms.text(ax_rms.get_xlim()[1] * 0.85 if ax_rms.get_xlim()[1] > 0 else 0.5,
                    z_mid, layer['name'], fontsize=8, ha='right',
                    va='center', color='gray', alpha=0.7)

    ax_rms.set_xlabel("σ_r (km) — dispersion RMS del haz", fontsize=14)
    ax_rms.set_ylabel("Altitud z (km)", fontsize=14)
    ax_rms.legend(fontsize=12)
    ax_rms.grid(True, alpha=0.3)
    ax_rms.tick_params(labelsize=12)

    plt.tight_layout()
    #plt.savefig(os.path.join(OUTPUT_DIR, "beam_rms_vs_altitude.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_rms)
    #print("  Dispersion RMS del haz vs altitud guardada.")

    # ── 4. Mapa XY de densidad por capa (vista superior) ─────────────
    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        layers = res['layers']
        wl_info = wavelengths[wl]
        n_layers = len(layers)

        n_total = len(paths)
        rng = np.random.default_rng(wl + 4000)
        sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)

        fig_xy, axes_xy = plt.subplots(1, n_layers, figsize=(5 * n_layers, 5))
        if n_layers == 1:
            axes_xy = [axes_xy]
        fig_xy.suptitle(
            f"Densidad de trayectorias (vista superior XY) — {wl_info['label']}\n"
            f"Concentracion del haz en cada capa",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            ax = axes_xy[li]
            z_bot = layer['z_bottom']
            z_top_l = layer['z_top']

            xs, ys = [], []
            for pi in sel:
                pts = np.asarray(paths[pi])
                mask = (pts[:, 2] >= z_bot) & (pts[:, 2] <= z_top_l)
                if np.any(mask):
                    xs.append(pts[mask, 0] * 1e-3)
                    ys.append(pts[mask, 1] * 1e-3)

            if xs:
                xs = np.concatenate(xs)
                ys = np.concatenate(ys)
                if len(xs) > 10:
                    x99 = np.percentile(np.abs(xs), 99)
                    y99 = np.percentile(np.abs(ys), 99)
                    lim = max(x99, y99, 0.1)
                    h = ax.hexbin(xs, ys, gridsize=50, cmap='hot',
                                  mincnt=1,
                                  extent=[-lim, lim, -lim, lim])
                    plt.colorbar(h, ax=ax, label='Conteo')
                    ax.set_aspect('equal')

            ax.set_xlabel("x (km)", fontsize=10)
            ax.set_ylabel("y (km)", fontsize=10)
            ax.set_title(f"{layer['name']}", fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.90])
        wl_dir = os.path.join(OUTPUT_DIR, f"{wl}nm")
        os.makedirs(wl_dir, exist_ok=True)
        plt.savefig(os.path.join(wl_dir, f"beam_xy_density_per_layer_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_xy)

    print("  Mapas XY de densidad por capa guardados.")


def plot_beam_concentration_zoomed(results_all, wavelengths, n_photons):
    """
    Concentracion del haz haciendo zoom a la zona de mayor densidad
    (el 'core' del haz), no al tamano total.

    Genera:
    1. Mapa r vs z centrado en el nucleo denso (percentil 50-80)
       con contornos de isodensidad.
    2. Cortes XY en cada capa con contornos concentricos mostrando
       donde se acumula el 50%, 75% y 90% de la energia.
    3. Perfil radial acumulado: fraccion de fotones contenida
       dentro de un radio r, por capa.
    """
    wl_list = sorted(wavelengths.keys())

    # ── Funcion auxiliar: recopilar puntos por bins de altitud ────────
    max_sample = 3000

    def _collect_points(paths, n_total, seed_offset):
        rng = np.random.default_rng(seed_offset)
        sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)
        all_x, all_y, all_z = [], [], []
        for pi in sel:
            pts = np.asarray(paths[pi])
            all_x.append(pts[:, 0])
            all_y.append(pts[:, 1])
            all_z.append(pts[:, 2])
        return (np.concatenate(all_x) * 1e-3,
                np.concatenate(all_y) * 1e-3,
                np.concatenate(all_z) * 1e-3)

    # ── 1. Mapa r vs z con zoom al core ──────────────────────────────
    fig_core, axes_core = plt.subplots(1, len(wl_list),
                                        figsize=(7 * len(wl_list), 8))
    if len(wl_list) == 1:
        axes_core = [axes_core]
    fig_core.suptitle(
        "Concentracion del haz — Zoom al nucleo de mayor densidad\n"
        "Rango radial limitado al percentil 80 · Contornos de isodensidad",
        fontweight='bold', fontsize=16,
    )

    for wi, wl in enumerate(wl_list):
        ax = axes_core[wi]
        res = results_all[wl]
        paths = res['paths']
        wl_info = wavelengths[wl]
        layers = res['layers']

        xs, ys, zs = _collect_points(paths, len(paths), wl + 5000)
        r = np.sqrt(xs**2 + ys**2)

        valid = np.isfinite(r) & np.isfinite(zs) & (zs >= 0) & (zs <= 90)
        r, zs = r[valid], zs[valid]
        if len(r) < 50:
            ax.text(0.5, 0.5, "Insuficientes datos", ha='center',
                    va='center', transform=ax.transAxes)
            continue

        # Zoom: percentil 80 del radio (el core denso)
        r_core = np.percentile(r, 80)
        r_core = max(r_core, 0.01)

        # Hist2d con zoom
        h2d, xedges, yedges, im = ax.hist2d(
            r, zs, bins=[80, 80],
            range=[[0, r_core], [0, 85]],
            cmap='magma', cmin=1,
        )
        plt.colorbar(im, ax=ax, label='Conteo de puntos')

        # Contornos de isodensidad
        xc = 0.5 * (xedges[:-1] + xedges[1:])
        yc = 0.5 * (yedges[:-1] + yedges[1:])
        h2d_smooth = h2d.T.copy()
        h2d_smooth[h2d_smooth == 0] = np.nan
        max_val = np.nanmax(h2d_smooth)
        if max_val > 0:
            levels = [max_val * f for f in [0.1, 0.3, 0.5, 0.7, 0.9]]
            levels = [l for l in levels if l > 0]
            if levels:
                ax.contour(xc, yc, h2d_smooth, levels=levels,
                           colors='white', linewidths=0.8, alpha=0.7)

        # Fronteras de capas
        for layer in layers:
            ax.axhline(layer['z_bottom'] * 1e-3, color='cyan',
                       lw=0.8, ls='--', alpha=0.6)
            ax.axhline(layer['z_top'] * 1e-3, color='cyan',
                       lw=0.8, ls='--', alpha=0.6)

        ax.set_xlabel("Distancia radial r (km)", fontsize=13)
        ax.set_ylabel("Altitud z (km)", fontsize=13)
        ax.set_title(f"{wl_info['label']}\n(zoom r < {r_core:.2f} km = P80)",
                     fontsize=14, fontweight='bold')
        ax.tick_params(labelsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    #plt.savefig(os.path.join(OUTPUT_DIR, "beam_concentration_zoomed_core.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_core)
    #print("  Concentracion del haz (zoom al core) guardada.")

    # ── 2. Cortes XY con contornos de contencion (50/75/90%) ─────────
    ref_wl = 500 if 500 in wl_list else wl_list[0]
    ref_layers = results_all[ref_wl]['layers']

    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        layers = res['layers']
        wl_info = wavelengths[wl]
        n_layers = len(layers)

        xs_all, ys_all, zs_all = _collect_points(paths, len(paths), wl + 6000)

        fig_xy, axes_xy = plt.subplots(1, n_layers, figsize=(5 * n_layers, 5))
        if n_layers == 1:
            axes_xy = [axes_xy]
        fig_xy.suptitle(
            f"Concentracion del haz por capa (zoom) — {wl_info['label']}\n"
            f"Circulos: radio que contiene 50%, 75%, 90% de los puntos",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            ax = axes_xy[li]
            z_bot = layer['z_bottom'] * 1e-3
            z_top_l = layer['z_top'] * 1e-3

            mask = (zs_all >= z_bot) & (zs_all <= z_top_l)
            x_lay = xs_all[mask]
            y_lay = ys_all[mask]

            if len(x_lay) < 20:
                ax.text(0.5, 0.5, "Pocos datos", ha='center',
                        va='center', transform=ax.transAxes, fontsize=10)
                ax.set_title(layer['name'], fontsize=11, fontweight='bold')
                continue

            # Centroide (zona de mayor concentracion)
            x_med = np.median(x_lay)
            y_med = np.median(y_lay)

            # Radios respecto al centroide
            r_from_center = np.sqrt((x_lay - x_med)**2 + (y_lay - y_med)**2)
            r50 = np.percentile(r_from_center, 50)
            r75 = np.percentile(r_from_center, 75)
            r90 = np.percentile(r_from_center, 90)

            # Zoom al P90
            lim = max(r90 * 1.3, 0.01)

            # Hexbin centrado en el centroide
            h = ax.hexbin(x_lay - x_med, y_lay - y_med,
                          gridsize=40, cmap='inferno', mincnt=1,
                          extent=[-lim, lim, -lim, lim])
            plt.colorbar(h, ax=ax, label='Conteo', shrink=0.8)

            # Circulos de contencion
            for r_val, pct, col_c in [(r50, '50%', 'lime'),
                                       (r75, '75%', 'cyan'),
                                       (r90, '90%', 'white')]:
                circle = plt.Circle((0, 0), r_val, fill=False,
                                    color=col_c, lw=1.5, ls='--')
                ax.add_patch(circle)
                ax.annotate(f'{pct}\nr={r_val:.3f} km',
                            xy=(r_val * 0.707, r_val * 0.707),
                            fontsize=7, color=col_c,
                            ha='left', va='bottom')

            ax.set_aspect('equal')
            ax.set_xlabel("Δx (km)", fontsize=10)
            ax.set_ylabel("Δy (km)", fontsize=10)
            ax.set_title(f"{layer['name']}", fontsize=11, fontweight='bold')
            ax.tick_params(labelsize=9)
            ax.plot(0, 0, '+', color='lime', markersize=8, mew=1.5)

        plt.tight_layout(rect=[0, 0, 1, 0.88])
        wl_dir = os.path.join(OUTPUT_DIR, f"{wl}nm")
        os.makedirs(wl_dir, exist_ok=True)
        plt.savefig(os.path.join(wl_dir,
                    f"beam_concentration_zoomed_xy_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_xy)

    print("  Cortes XY con contornos de contencion guardados.")

    # ── 3. Perfil radial acumulado por capa ──────────────────────────
    fig_cdf, axes_cdf = plt.subplots(1, len(ref_layers),
                                      figsize=(5 * len(ref_layers), 5))
    if len(ref_layers) == 1:
        axes_cdf = [axes_cdf]
    fig_cdf.suptitle(
        "Fraccion acumulada de puntos vs radio — por capa\n"
        "Muestra como de concentrado esta el haz (curva mas empinada = mas concentrado)",
        fontweight='bold', fontsize=15,
    )

    for li, layer in enumerate(ref_layers):
        ax = axes_cdf[li]
        z_bot = layer['z_bottom'] * 1e-3
        z_top_l = layer['z_top'] * 1e-3

        for wl in wl_list:
            res = results_all[wl]
            paths = res['paths']
            wl_info = wavelengths[wl]

            xs_a, ys_a, zs_a = _collect_points(paths, len(paths), wl + 7000)
            mask = (zs_a >= z_bot) & (zs_a <= z_top_l)
            x_l, y_l = xs_a[mask], ys_a[mask]
            if len(x_l) < 20:
                continue

            # Radio desde centroide
            x_med = np.median(x_l)
            y_med = np.median(y_l)
            r_c = np.sqrt((x_l - x_med)**2 + (y_l - y_med)**2)
            r_sorted = np.sort(r_c)
            cdf = np.arange(1, len(r_sorted) + 1) / len(r_sorted)

            # Submuestrear para graficar rapido
            step = max(1, len(r_sorted) // 500)
            ax.plot(r_sorted[::step], cdf[::step], '-',
                    color=wl_info['color'], lw=2.0,
                    label=wl_info['label'])

            # Marcar r50
            r50 = np.percentile(r_c, 50)
            ax.axvline(r50, color=wl_info['color'], lw=0.8, ls=':',
                       alpha=0.5)

        ax.set_xlabel("Radio desde centroide (km)", fontsize=11)
        ax.set_ylabel("Fraccion acumulada", fontsize=11)
        ax.set_title(f"{layer['name']}", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.02)
        ax.axhline(0.5, color='gray', lw=0.5, ls=':', alpha=0.4)
        ax.axhline(0.9, color='gray', lw=0.5, ls=':', alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    #plt.savefig(os.path.join(OUTPUT_DIR, "beam_radial_cdf_per_layer.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_cdf)
    #print("  Perfil radial acumulado por capa guardado.")


def save_beam_envelope_3d_html(results_all, wavelengths,
                                percentiles=(50, 75, 90),
                                n_z_slices=60, max_sample=3000):
    """
    Genera un HTML 3D interactivo (plotly) que muestra la 'envolvente'
    del haz como una superficie tipo cono/embudo/cilindro.

    Para cada altitud z, calcula el radio que contiene el P% de las
    trayectorias (respecto al centroide). Luego dibuja la superficie
    de revolucion resultante como un Mesh3d semitransparente.

    Esto permite ver como el haz se expande (cono), se comprime
    (cuello de botella) o se mantiene (cilindro) al atravesar las capas.

    Se genera un HTML por longitud de onda + uno combinado.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  AVISO: plotly no instalado — no se genero envolvente 3D.")
        return

    wl_list = sorted(wavelengths.keys())
    n_phi = 36  # puntos angulares para la superficie de revolucion
    phi = np.linspace(0, 2 * np.pi, n_phi + 1)

    wl_rgba_solid = {
        440: ('rgba(80,80,255,{a})', 'rgb(50,50,220)'),
        500: ('rgba(50,200,50,{a})', 'rgb(30,160,30)'),
        675: ('rgba(240,60,60,{a})', 'rgb(200,40,40)'),
    }

    pct_opacity = {50: 0.35, 75: 0.20, 90: 0.12}
    pct_colors_generic = {50: 'rgba(255,200,0,{a})', 75: 'rgba(255,100,0,{a})',
                          90: 'rgba(180,0,0,{a})'}

    def _compute_envelope(paths, n_total, seed_off, z_min_km, z_max_km):
        """Calcula radio de envolvente por altitud."""
        rng = np.random.default_rng(seed_off)
        sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)

        all_x, all_y, all_z = [], [], []
        for pi in sel:
            pts = np.asarray(paths[pi])
            all_x.append(pts[:, 0] * 1e-3)
            all_y.append(pts[:, 1] * 1e-3)
            all_z.append(pts[:, 2] * 1e-3)
        all_x = np.concatenate(all_x)
        all_y = np.concatenate(all_y)
        all_z = np.concatenate(all_z)

        z_edges = np.linspace(z_min_km, z_max_km, n_z_slices + 1)
        z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])

        envelope = {p: np.full(len(z_mids), np.nan) for p in percentiles}
        centroids_x = np.full(len(z_mids), np.nan)
        centroids_y = np.full(len(z_mids), np.nan)

        for zi in range(len(z_mids)):
            mask = (all_z >= z_edges[zi]) & (all_z < z_edges[zi + 1])
            n_pts = np.sum(mask)
            if n_pts < 15:
                continue

            xm = all_x[mask]
            ym = all_y[mask]
            cx = np.median(xm)
            cy = np.median(ym)
            centroids_x[zi] = cx
            centroids_y[zi] = cy

            r = np.sqrt((xm - cx)**2 + (ym - cy)**2)
            for p in percentiles:
                envelope[p][zi] = np.percentile(r, p)

        return z_mids, envelope, centroids_x, centroids_y

    def _build_surface(z_mids, radii, cx, cy, phi_arr):
        """Construye vertices de superficie de revolucion."""
        valid = np.isfinite(radii) & np.isfinite(cx) & np.isfinite(cy)
        z_v = z_mids[valid]
        r_v = radii[valid]
        cx_v = cx[valid]
        cy_v = cy[valid]

        if len(z_v) < 3:
            return None, None, None, None, None, None

        nz = len(z_v)
        nphi = len(phi_arr)

        X = np.zeros((nz, nphi))
        Y = np.zeros((nz, nphi))
        Z = np.zeros((nz, nphi))

        for i in range(nz):
            X[i, :] = cx_v[i] + r_v[i] * np.cos(phi_arr)
            Y[i, :] = cy_v[i] + r_v[i] * np.sin(phi_arr)
            Z[i, :] = z_v[i]

        # Triangulacion para Mesh3d
        I_tri, J_tri, K_tri = [], [], []
        for i in range(nz - 1):
            for j in range(nphi - 1):
                p00 = i * nphi + j
                p01 = i * nphi + j + 1
                p10 = (i + 1) * nphi + j
                p11 = (i + 1) * nphi + j + 1
                I_tri.extend([p00, p00])
                J_tri.extend([p01, p10])
                K_tri.extend([p10, p11])

        return (X.flatten(), Y.flatten(), Z.flatten(),
                I_tri, J_tri, K_tri)

    # ── HTML individual por longitud de onda ─────────────────────────
    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        layers = res['layers']
        wl_info = wavelengths[wl]

        z_mids, envelope, cx, cy = _compute_envelope(
            paths, len(paths), wl + 8000, 0.0, 85.0)

        fig = go.Figure()

        # Superficie para cada percentil
        for pct in sorted(percentiles):
            result = _build_surface(z_mids, envelope[pct], cx, cy, phi)
            if result[0] is None:
                continue
            xf, yf, zf, ii, jj, kk = result

            rgba_tmpl = wl_rgba_solid.get(wl, pct_colors_generic[pct])
            if isinstance(rgba_tmpl, tuple):
                rgba_tmpl = rgba_tmpl[0]
            opacity = pct_opacity.get(pct, 0.15)

            fig.add_trace(go.Mesh3d(
                x=xf, y=yf, z=zf,
                i=ii, j=jj, k=kk,
                color=rgba_tmpl.format(a=opacity),
                opacity=opacity,
                name=f'P{pct} — r contiene {pct}% de fotones',
                showlegend=True,
                hoverinfo='name',
                flatshading=True,
            ))

        # Eje central (centroide)
        valid_c = np.isfinite(cx) & np.isfinite(cy)
        if np.any(valid_c):
            fig.add_trace(go.Scatter3d(
                x=cx[valid_c], y=cy[valid_c], z=z_mids[valid_c],
                mode='lines',
                line=dict(color='yellow', width=4, dash='dash'),
                name='Eje del haz (centroide)',
                showlegend=True,
            ))

        # Planos de capas
        _add_layer_planes(fig, layers,
                          float(np.nanmin(cx)) - 2, float(np.nanmax(cx)) + 2,
                          float(np.nanmin(cy)) - 2, float(np.nanmax(cy)) + 2)

        fig.update_layout(
            title=(f"Envolvente 3D del haz — {wl_info['label']}<br>"
                   f"Superficies: radio que contiene {list(percentiles)}% de trayectorias"),
            scene=dict(
                xaxis_title="x (km)", yaxis_title="y (km)",
                zaxis_title="z (km)", aspectmode='data',
            ),
            width=1200, height=900,
        )

        wl_dir = os.path.join(OUTPUT_DIR, f"{wl}nm")
        os.makedirs(wl_dir, exist_ok=True)
        out_path = os.path.join(wl_dir, f"beam_envelope_3D_{wl}nm.html")
        fig.write_html(out_path, include_plotlyjs=True)

    print("  Envolventes 3D del haz por λ guardadas.")

    # ── HTML combinado: las 3 longitudes de onda ─────────────────────
    fig_comb = go.Figure()
    pct_main = CONE_PCT  # percentil principal para la comparacion combinada

    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        wl_info = wavelengths[wl]

        z_mids, envelope, cx, cy = _compute_envelope(
            paths, len(paths), wl + 9000, 0.0, 85.0)

        result = _build_surface(z_mids, envelope[pct_main], cx, cy, phi)
        if result[0] is None:
            continue
        xf, yf, zf, ii, jj, kk = result

        rgba_tmpl, border_col = wl_rgba_solid.get(
            wl, ('rgba(128,128,128,{a})', 'rgb(100,100,100)'))

        fig_comb.add_trace(go.Mesh3d(
            x=xf, y=yf, z=zf,
            i=ii, j=jj, k=kk,
            color=rgba_tmpl.format(a=0.22),
            opacity=0.22,
            name=f'{wl_info["label"]} — P{pct_main}',
            showlegend=True,
            hoverinfo='name',
            flatshading=True,
        ))

        # Eje central
        valid_c = np.isfinite(cx) & np.isfinite(cy)
        if np.any(valid_c):
            fig_comb.add_trace(go.Scatter3d(
                x=cx[valid_c], y=cy[valid_c], z=z_mids[valid_c],
                mode='lines',
                line=dict(color=border_col, width=3, dash='dash'),
                name=f'Eje — {wl_info["label"]}',
                showlegend=True,
            ))

    # Capas
    ref_layers = results_all[wl_list[0]]['layers']
    _add_layer_planes(fig_comb, ref_layers, -5, 5, -5, 5)

    fig_comb.update_layout(
        title=(f"Envolvente 3D del haz — Comparacion multi-λ<br>"
               f"Superficie P{pct_main}: radio que contiene {pct_main}% de trayectorias"),
        scene=dict(
            xaxis_title="x (km)", yaxis_title="y (km)",
            zaxis_title="z (km)", aspectmode='data',
        ),
        width=1300, height=950,
        legend=dict(font=dict(size=12)),
    )

    out_path = os.path.join(OUTPUT_DIR, "beam_envelope_3D_combined.html")
    fig_comb.write_html(out_path, include_plotlyjs=True)
    print(f"  Envolvente 3D combinada guardada en: {out_path}")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 6: CONOS P90 POR CAPA — CAMINO OPTICO INDIVIDUAL          ║
# ╚═══════════════════════════════════════════════════════════════════╝

def _collect_layer_points(paths, layer, max_sample, seed):
    """Recopila puntos de trayectorias dentro de una capa."""
    z_bot = layer['z_bottom']
    z_top = layer['z_top']
    n_total = len(paths)
    rng = np.random.default_rng(seed)
    sel = rng.choice(n_total, size=min(max_sample, n_total), replace=False)

    xs, ys, zs = [], [], []
    for pi in sel:
        pts = np.asarray(paths[pi])
        mask = (pts[:, 2] >= z_bot) & (pts[:, 2] <= z_top)
        if np.any(mask):
            xs.append(pts[mask, 0] * 1e-3)
            ys.append(pts[mask, 1] * 1e-3)
            zs.append(pts[mask, 2] * 1e-3)

    if not xs:
        return None, None, None
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)


def _compute_layer_cone(xs, ys, zs, z_bot_km, z_top_km, n_slices=20):
    """
    Calcula el cono P{CONE_PCT} dentro de una capa.
    Retorna: z_mids, r_pct, cx, cy (centroide y radio por rebanada).
    Aplica suavizado para eliminar ruido estadístico en el perfil.
    """
    z_edges = np.linspace(z_bot_km, z_top_km, n_slices + 1)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])

    r_pct = np.full(len(z_mids), np.nan)
    cx = np.full(len(z_mids), np.nan)
    cy = np.full(len(z_mids), np.nan)
    areas = np.full(len(z_mids), np.nan)

    for i in range(len(z_mids)):
        mask = (zs >= z_edges[i]) & (zs < z_edges[i + 1])
        if np.sum(mask) < 10:
            continue
        xm, ym = xs[mask], ys[mask]
        cx[i] = np.median(xm)
        cy[i] = np.median(ym)
        r = np.sqrt((xm - cx[i])**2 + (ym - cy[i])**2)
        r_pct[i] = np.percentile(r, CONE_PCT)
        areas[i] = np.pi * r_pct[i]**2  # km²

    return z_mids, r_pct, cx, cy, areas


def plot_cone_per_layer(results_all, wavelengths, max_sample=3000):
    """
    Para cada capa y longitud de onda:
    1. Calcula el cono P{CONE_PCT} (radio que contiene {CONE_PCT}% de los haces).
    2. Genera un grafico 2D de la concentracion dentro del cono:
       - Perfil radial del cono (r_pct vs z) por capa individual.
       - Area del cono vs altitud.
       - Densidad relativa (puntos/area) vs altitud dentro del cono.
    3. Genera un HTML 3D interactivo con el cono de cada capa.
    4. Genera un HTML 3D combinado mostrando todos los conos apilados.

    Todo se guarda en {wl}nm/conos/
    """
    wl_list = sorted(wavelengths.keys())

    n_phi = 36
    phi_arr = np.linspace(0, 2 * np.pi, n_phi + 1)

    try:
        import plotly.graph_objects as go
        has_plotly = True
    except ImportError:
        has_plotly = False
        print("  AVISO: plotly no instalado — se omiten HTMLs 3D de conos.")

    wl_rgba = {
        440: ('rgba(80,80,255,{a})', 'rgb(50,50,220)'),
        500: ('rgba(50,200,50,{a})', 'rgb(30,160,30)'),
        675: ('rgba(240,60,60,{a})', 'rgb(200,40,40)'),
    }

    layer_colors_plotly = [
        ('rgba(255,100,100,{a})', 'rgb(200,60,60)'),   # Capa limite
        ('rgba(255,200,80,{a})',  'rgb(200,160,40)'),   # Troposfera libre
        ('rgba(80,160,255,{a})',  'rgb(40,120,200)'),   # Troposfera alta
        ('rgba(160,100,255,{a})', 'rgb(120,60,200)'),   # Estratosfera
        ('rgba(80,220,160,{a})',  'rgb(40,180,120)'),   # Mesosfera
    ]
    layer_colors_mpl = ['#CC4444', '#CC9933', '#4488CC', '#7744CC', '#44AA77']

    def _build_cone_surface(z_mids, r_pct, cx, cy):
        """Construye mesh de superficie de revolucion para un cono."""
        valid = np.isfinite(r_pct) & np.isfinite(cx) & np.isfinite(cy)
        zv = z_mids[valid]
        rv = r_pct[valid]
        cxv = cx[valid]
        cyv = cy[valid]
        if len(zv) < 3:
            return None

        nz = len(zv)
        nphi = len(phi_arr)
        X = np.zeros((nz, nphi))
        Y = np.zeros((nz, nphi))
        Z = np.zeros((nz, nphi))
        for i in range(nz):
            X[i, :] = cxv[i] + rv[i] * np.cos(phi_arr)
            Y[i, :] = cyv[i] + rv[i] * np.sin(phi_arr)
            Z[i, :] = zv[i]

        I_t, J_t, K_t = [], [], []
        for i in range(nz - 1):
            for j in range(nphi - 1):
                p00 = i * nphi + j
                p01 = i * nphi + j + 1
                p10 = (i + 1) * nphi + j
                p11 = (i + 1) * nphi + j + 1
                I_t.extend([p00, p00])
                J_t.extend([p01, p10])
                K_t.extend([p10, p11])

        return (X.flatten(), Y.flatten(), Z.flatten(), I_t, J_t, K_t)

    # ══════════════════════════════════════════════════════════════════
    #  LOOP POR LONGITUD DE ONDA
    # ══════════════════════════════════════════════════════════════════
    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        layers = res['layers']
        wl_info = wavelengths[wl]
        n_layers = len(layers)

        conos_dir = os.path.join(OUTPUT_DIR, f"{wl}nm", "conos")
        os.makedirs(conos_dir, exist_ok=True)

        # ── Calcular conos para todas las capas ──────────────────────
        cone_data = []  # (z_mids, r_pct, cx, cy, areas) por capa
        for li, layer in enumerate(layers):
            xs, ys, zs = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 10000)
            if xs is None:
                cone_data.append(None)
                continue
            z_bot_km = layer['z_bottom'] * 1e-3
            z_top_km = layer['z_top'] * 1e-3
            n_slices = max(10, int((z_top_km - z_bot_km) / 0.5))
            n_slices = min(n_slices, 50)
            result = _compute_layer_cone(xs, ys, zs, z_bot_km, z_top_km,
                                          n_slices=n_slices)
            cone_data.append(result)

        # ── 1. Grafico 2D: perfil del cono r_pct vs z, por capa ───────
        fig_prof, axes_prof = plt.subplots(1, n_layers,
                                            figsize=(5 * n_layers, 6))
        if n_layers == 1:
            axes_prof = [axes_prof]
        fig_prof.suptitle(
            f"Perfil del cono P{CONE_PCT} por capa — {wl_info['label']}\n"
            f"Radio que contiene el {CONE_PCT}% de las trayectorias",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            ax = axes_prof[li]
            cd = cone_data[li]
            col = layer_colors_mpl[li % len(layer_colors_mpl)]

            if cd is None:
                ax.text(0.5, 0.5, "Sin datos", ha='center', va='center',
                        transform=ax.transAxes)
                ax.set_title(layer['name'], fontsize=11, fontweight='bold')
                continue

            z_mids, r_pct, cx_c, cy_c, areas = cd
            valid = np.isfinite(r_pct)

            # Perfil r_pct vs z (simetrico: -r_pct y +r_pct)
            ax.fill_betweenx(z_mids[valid], -r_pct[valid], r_pct[valid],
                             color=col, alpha=0.3, label=f'Cono P{CONE_PCT}')
            ax.plot(r_pct[valid], z_mids[valid], '-', color=col, lw=2)
            ax.plot(-r_pct[valid], z_mids[valid], '-', color=col, lw=2)
            ax.axvline(0, color='gray', lw=0.5, ls=':')

            # Anotar r_pct medio
            r_pct_mean = np.nanmean(r_pct[valid])
            ax.annotate(f'r_P{CONE_PCT} medio = {r_pct_mean:.3f} km',
                        xy=(0.05, 0.95), xycoords='axes fraction',
                        fontsize=9, va='top',
                        bbox=dict(boxstyle='round,pad=0.3',
                                  facecolor='white', alpha=0.8))

            ax.set_xlabel(f"Radio r_P{CONE_PCT} (km)", fontsize=11)
            ax.set_ylabel("Altitud z (km)", fontsize=11)
            ax.set_title(layer['name'], fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9, loc='lower right')

        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.savefig(os.path.join(conos_dir, f"cone_profile_per_layer_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_prof)

        # ── 2. Area del cono y densidad relativa vs z ────────────────
        fig_ad, (ax_area, ax_dens) = plt.subplots(1, 2, figsize=(14, 7))
        fig_ad.suptitle(
            f"Area del cono P{CONE_PCT} y densidad de trayectorias — {wl_info['label']}",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            cd = cone_data[li]
            col = layer_colors_mpl[li % len(layer_colors_mpl)]
            if cd is None:
                continue
            z_mids, r_pct, cx_c, cy_c, areas = cd
            valid = np.isfinite(areas)
            if not np.any(valid):
                continue

            ax_area.plot(areas[valid], z_mids[valid], 'o-', color=col,
                         lw=2, markersize=3, label=layer['name'])

            # Densidad: recontar puntos dentro del cono en cada rebanada
            xs, ys, zs = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 11000)
            if xs is None:
                continue

            z_bot_km = layer['z_bottom'] * 1e-3
            z_top_km = layer['z_top'] * 1e-3
            n_slices = len(z_mids)
            z_edges = np.linspace(z_bot_km, z_top_km, n_slices + 1)

            densities = np.full(n_slices, np.nan)
            for i in range(n_slices):
                if not np.isfinite(r_pct[i]) or not np.isfinite(cx_c[i]):
                    continue
                m = ((zs >= z_edges[i]) & (zs < z_edges[i + 1]))
                if np.sum(m) < 5:
                    continue
                r_from_c = np.sqrt((xs[m] - cx_c[i])**2 +
                                   (ys[m] - cy_c[i])**2)
                n_inside = np.sum(r_from_c <= r_pct[i])
                a = areas[i]
                if a > 0:
                    densities[i] = n_inside / a

            valid_d = np.isfinite(densities)
            if np.any(valid_d):
                ax_dens.plot(densities[valid_d], z_mids[valid_d], 'o-',
                             color=col, lw=2, markersize=3,
                             label=layer['name'])

        ax_area.set_xlabel(f"Area del cono P{CONE_PCT} (km²)", fontsize=13)
        ax_area.set_ylabel("Altitud z (km)", fontsize=13)
        ax_area.set_title("Area de seccion transversal", fontsize=13,
                          fontweight='bold')
        ax_area.legend(fontsize=9)
        ax_area.grid(True, alpha=0.3)

        ax_dens.set_xlabel("Densidad (puntos / km²)", fontsize=13)
        ax_dens.set_ylabel("Altitud z (km)", fontsize=13)
        ax_dens.set_title(f"Concentracion dentro del cono P{CONE_PCT}", fontsize=13,
                          fontweight='bold')
        ax_dens.legend(fontsize=9)
        ax_dens.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.savefig(os.path.join(conos_dir, f"cone_area_density_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_ad)

        # ── 3. Concentracion XY dentro del cono, por capa ────────────
        fig_cxy, axes_cxy = plt.subplots(1, n_layers,
                                          figsize=(5 * n_layers, 5))
        if n_layers == 1:
            axes_cxy = [axes_cxy]
        fig_cxy.suptitle(
            f"Distribucion XY dentro del cono P{CONE_PCT} — {wl_info['label']}\n"
            f"Solo puntos dentro del radio r_P{CONE_PCT} de cada rebanada",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            ax = axes_cxy[li]
            cd = cone_data[li]
            col = layer_colors_mpl[li % len(layer_colors_mpl)]

            if cd is None:
                ax.text(0.5, 0.5, "Sin datos", ha='center', va='center',
                        transform=ax.transAxes)
                ax.set_title(layer['name'], fontsize=11, fontweight='bold')
                continue

            z_mids_c, r_pct_c, cx_c, cy_c, _ = cd
            xs, ys, zs = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 12000)
            if xs is None:
                ax.text(0.5, 0.5, "Sin datos", ha='center', va='center',
                        transform=ax.transAxes)
                ax.set_title(layer['name'], fontsize=11, fontweight='bold')
                continue

            # Filtrar puntos dentro del cono
            z_bot_km = layer['z_bottom'] * 1e-3
            z_top_km = layer['z_top'] * 1e-3
            n_slices = len(z_mids_c)
            z_edges = np.linspace(z_bot_km, z_top_km, n_slices + 1)

            x_in, y_in = [], []
            for i in range(n_slices):
                if not np.isfinite(r_pct_c[i]) or not np.isfinite(cx_c[i]):
                    continue
                m = (zs >= z_edges[i]) & (zs < z_edges[i + 1])
                if np.sum(m) < 2:
                    continue
                r_fc = np.sqrt((xs[m] - cx_c[i])**2 +
                               (ys[m] - cy_c[i])**2)
                inside = r_fc <= r_pct_c[i]
                if np.any(inside):
                    # Centrar respecto al centroide medio
                    cx_mean = np.nanmean(cx_c)
                    cy_mean = np.nanmean(cy_c)
                    x_in.append(xs[m][inside] - cx_mean)
                    y_in.append(ys[m][inside] - cy_mean)

            if x_in:
                x_in = np.concatenate(x_in)
                y_in = np.concatenate(y_in)
                if len(x_in) > 10:
                    lim = max(np.percentile(np.abs(x_in), 98),
                              np.percentile(np.abs(y_in), 98), 0.001)
                    h = ax.hexbin(x_in, y_in, gridsize=35, cmap='hot',
                                  mincnt=1,
                                  extent=[-lim, lim, -lim, lim])
                    plt.colorbar(h, ax=ax, label='Conteo', shrink=0.8)
                    # Circulo P{CONE_PCT} medio
                    r_pct_mean = np.nanmean(r_pct_c[np.isfinite(r_pct_c)])
                    circle = plt.Circle((0, 0), r_pct_mean, fill=False,
                                        color='cyan', lw=1.5, ls='--')
                    ax.add_patch(circle)
                    ax.set_aspect('equal')

            ax.set_xlabel("Δx (km)", fontsize=10)
            ax.set_ylabel("Δy (km)", fontsize=10)
            ax.set_title(f"{layer['name']}", fontsize=11, fontweight='bold')
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.2)

        plt.tight_layout(rect=[0, 0, 1, 0.88])
        #plt.savefig(os.path.join(conos_dir,
        #            f"cone_xy_concentration_{wl}nm.png"),
        #            dpi=150, bbox_inches='tight')
        plt.close(fig_cxy)

        # ── 4. HTML 3D: cono individual por capa ─────────────────────
        if not has_plotly:
            continue

        for li, layer in enumerate(layers):
            cd = cone_data[li]
            if cd is None:
                continue

            z_mids_c, r_pct_c, cx_c, cy_c, _ = cd
            surf = _build_cone_surface(z_mids_c, r_pct_c, cx_c, cy_c)
            if surf is None:
                continue

            xf, yf, zf, ii, jj, kk = surf
            rgba_t, border_c = layer_colors_plotly[li % len(layer_colors_plotly)]

            fig = go.Figure()

            # Superficie del cono
            fig.add_trace(go.Mesh3d(
                x=xf, y=yf, z=zf, i=ii, j=jj, k=kk,
                color=rgba_t.format(a=0.30),
                opacity=0.30,
                name=f'Cono P{CONE_PCT} — {layer["name"]}',
                showlegend=True, hoverinfo='name', flatshading=True,
            ))

            # Trayectorias dentro de esta capa (mas haces para mejor visual)
            n_traj_show = min(1500, len(paths))
            rng_t = np.random.default_rng(wl + li * 100 + 13000)
            sel_t = rng_t.choice(len(paths), size=n_traj_show, replace=False)

            color_map_et = {
                'Esp_adel':  'rgba(60,179,113,0.4)',
                'Esp_atras': 'rgba(255,99,71,0.4)',
                'lateral':   'rgba(255,140,0,0.3)',
                'absorbed':  'rgba(0,0,0,0.3)',
            }
            legend_added = set()
            exit_type = res['exit_type']

            for pi in sel_t:
                segs = _extract_segments_in_layer(
                    paths[pi], layer['z_bottom'], layer['z_top'])
                et = exit_type[pi]
                traj_col = color_map_et.get(et, 'rgba(128,128,128,0.3)')
                lbl_et = {'Esp_adel': 'Esp. adel', 'Esp_atras': 'Retro',
                          'lateral': 'Lateral', 'absorbed': 'Absorbido'
                          }.get(et, et)
                for seg in segs:
                    show_l = lbl_et not in legend_added
                    legend_added.add(lbl_et)
                    fig.add_trace(go.Scatter3d(
                        x=seg[:, 0] * 1e-3, y=seg[:, 1] * 1e-3,
                        z=seg[:, 2] * 1e-3,
                        mode='lines',
                        line=dict(color=traj_col, width=1.2),
                        name=lbl_et, showlegend=show_l,
                        legendgroup=lbl_et, hoverinfo='skip',
                    ))

            # Eje del haz
            valid_c = np.isfinite(cx_c) & np.isfinite(cy_c)
            if np.any(valid_c):
                fig.add_trace(go.Scatter3d(
                    x=cx_c[valid_c], y=cy_c[valid_c],
                    z=z_mids_c[valid_c],
                    mode='lines+markers',
                    line=dict(color='yellow', width=4),
                    marker=dict(size=2, color='yellow'),
                    name='Eje del haz', showlegend=True,
                ))

            z_bot_km = layer['z_bottom'] * 1e-3
            z_top_km = layer['z_top'] * 1e-3

            # Rango XY ajustado al tamano maximo del cono en esta capa
            r_pct_max = np.nanmax(r_pct_c[np.isfinite(r_pct_c)]) if np.any(np.isfinite(r_pct_c)) else 1.0
            cx_mid = np.nanmean(cx_c[np.isfinite(cx_c)]) if np.any(np.isfinite(cx_c)) else 0.0
            cy_mid = np.nanmean(cy_c[np.isfinite(cy_c)]) if np.any(np.isfinite(cy_c)) else 0.0
            xy_margin = r_pct_max * 1.4  # 40% de margen extra

            fig.update_layout(
                title=(f"Cono P{CONE_PCT} — {layer['name']} — {wl_info['label']}<br>"
                       f"z = [{z_bot_km:.0f}, {z_top_km:.0f}] km · "
                       f"r_P{CONE_PCT} max = {r_pct_max:.3f} km · "
                       f"Radio contiene {CONE_PCT}% de trayectorias"),
                scene=dict(
                    xaxis_title="x (km)", yaxis_title="y (km)",
                    zaxis_title="z (km)", aspectmode='data',
                    xaxis=dict(range=[cx_mid - xy_margin,
                                      cx_mid + xy_margin]),
                    yaxis=dict(range=[cy_mid - xy_margin,
                                      cy_mid + xy_margin]),
                    zaxis=dict(range=[z_bot_km, z_top_km]),
                ),
                width=1100, height=850,
            )

            safe_name = layer['name'].split('(')[0].strip().replace(' ', '_')
            out_path = os.path.join(
                conos_dir, f"cone_3D_layer{li+1}_{safe_name}_{wl}nm.html")
            fig.write_html(out_path, include_plotlyjs=True)

        # ── 5. HTML 3D: todos los conos apilados ─────────────────────
        fig_all = go.Figure()

        # Calcular r_pct maximo global para ajustar los planos
        global_r_pct_max = 0.0
        global_cx_all = []
        global_cy_all = []

        for li, layer in enumerate(layers):
            cd = cone_data[li]
            if cd is None:
                continue

            z_mids_c, r_pct_c, cx_c, cy_c, _ = cd
            surf = _build_cone_surface(z_mids_c, r_pct_c, cx_c, cy_c)
            if surf is None:
                continue

            xf, yf, zf, ii, jj, kk = surf
            rgba_t, border_c = layer_colors_plotly[li % len(layer_colors_plotly)]

            fig_all.add_trace(go.Mesh3d(
                x=xf, y=yf, z=zf, i=ii, j=jj, k=kk,
                color=rgba_t.format(a=0.25),
                opacity=0.25,
                name=f'{layer["name"]}',
                showlegend=True, legendgroup=f'cone_{li}',
                hoverinfo='name', flatshading=True,
            ))

            # Eje
            valid_c = np.isfinite(cx_c) & np.isfinite(cy_c)
            if np.any(valid_c):
                fig_all.add_trace(go.Scatter3d(
                    x=cx_c[valid_c], y=cy_c[valid_c],
                    z=z_mids_c[valid_c],
                    mode='lines',
                    line=dict(color=border_c, width=3, dash='dash'),
                    name=f'Eje — {layer["name"]}',
                    showlegend=False, legendgroup=f'cone_{li}',
                ))
                global_cx_all.append(cx_c[valid_c])
                global_cy_all.append(cy_c[valid_c])

            # Actualizar r_pct maximo global
            r_pct_valid = r_pct_c[np.isfinite(r_pct_c)]
            if len(r_pct_valid) > 0:
                global_r_pct_max = max(global_r_pct_max, float(np.max(r_pct_valid)))

        # Planos de frontera ajustados al tamano del cono mas grande
        if global_cx_all:
            all_cx = np.concatenate(global_cx_all)
            all_cy = np.concatenate(global_cy_all)
            cx_center = float(np.mean(all_cx))
            cy_center = float(np.mean(all_cy))
            # Margen: el r_pct maximo + 30%
            plane_margin = max(global_r_pct_max * 1.3, 0.5)
            _add_layer_planes(fig_all, layers,
                              cx_center - plane_margin,
                              cx_center + plane_margin,
                              cy_center - plane_margin,
                              cy_center + plane_margin)

            fig_all.update_layout(
                scene=dict(
                    xaxis=dict(range=[cx_center - plane_margin,
                                      cx_center + plane_margin]),
                    yaxis=dict(range=[cy_center - plane_margin,
                                      cy_center + plane_margin]),
                ),
            )

        fig_all.update_layout(
            title=(f"Conos P{CONE_PCT} apilados — {wl_info['label']}<br>"
                   f"Camino optico por capa · {CONE_PCT}% de trayectorias · "
                   f"r_P{CONE_PCT} max global = {global_r_pct_max:.3f} km"),
            scene=dict(
                xaxis_title="x (km)", yaxis_title="y (km)",
                zaxis_title="z (km)", aspectmode='data',
            ),
            width=1200, height=900,
            legend=dict(font=dict(size=11)),
        )

        out_path = os.path.join(conos_dir,
                                f"cone_3D_all_layers_{wl}nm.html")
        fig_all.write_html(out_path, include_plotlyjs=True)

        print(f"  Conos P{CONE_PCT} para {wl_info['label']} guardados en {conos_dir}")

    # ── Grafico comparativo multi-λ: r_pct medio por capa ──────────────
    ref_layers = results_all[wl_list[0]]['layers']
    layer_names = [L['name'] for L in ref_layers]
    n_layers = len(layer_names)
    n_wl = len(wl_list)

    fig_comp, (ax_r, ax_a) = plt.subplots(1, 2, figsize=(16, 7))
    fig_comp.suptitle(
        f"Comparacion multi-λ del cono P{CONE_PCT} por capa\n"
        f"Radio medio y area media que contiene el {CONE_PCT}% de las trayectorias",
        fontweight='bold', fontsize=15,
    )

    x_pos = np.arange(n_layers)
    width = 0.25

    for wi, wl in enumerate(wl_list):
        res = results_all[wl]
        paths = res['paths']
        layers = res['layers']
        wl_info = wavelengths[wl]

        r_pct_means = []
        area_means = []
        for li, layer in enumerate(layers):
            xs, ys, zs = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 14000)
            if xs is None:
                r_pct_means.append(0)
                area_means.append(0)
                continue
            z_bot_km = layer['z_bottom'] * 1e-3
            z_top_km = layer['z_top'] * 1e-3
            n_sl = max(10, int((z_top_km - z_bot_km) / 0.5))
            n_sl = min(n_sl, 50)
            z_m, r_pct, _, _, areas = _compute_layer_cone(
                xs, ys, zs, z_bot_km, z_top_km, n_slices=n_sl)
            r_pct_means.append(np.nanmean(r_pct) if np.any(np.isfinite(r_pct)) else 0)
            area_means.append(np.nanmean(areas) if np.any(np.isfinite(areas)) else 0)

        bars_r = ax_r.bar(x_pos + wi * width, r_pct_means, width,
                          color=wl_info['color'], alpha=0.8,
                          label=wl_info['label'],
                          edgecolor='black', linewidth=0.5)
        for bar, v in zip(bars_r, r_pct_means):
            if v > 0:
                ax_r.text(bar.get_x() + bar.get_width()/2,
                          bar.get_height() + 0.001,
                          f'{v:.3f}', ha='center', va='bottom', fontsize=8)

        bars_a = ax_a.bar(x_pos + wi * width, area_means, width,
                          color=wl_info['color'], alpha=0.8,
                          label=wl_info['label'],
                          edgecolor='black', linewidth=0.5)
        for bar, v in zip(bars_a, area_means):
            if v > 0:
                ax_a.text(bar.get_x() + bar.get_width()/2,
                          bar.get_height() + 0.0001,
                          f'{v:.4f}', ha='center', va='bottom', fontsize=8)

    ax_r.set_xticks(x_pos + width)
    ax_r.set_xticklabels(layer_names, rotation=15, ha='right', fontsize=9)
    ax_r.set_ylabel(f"Radio medio r_P{CONE_PCT} (km)", fontsize=13)
    ax_r.set_title(f"Radio del cono P{CONE_PCT}", fontsize=13, fontweight='bold')
    ax_r.legend(fontsize=10)
    ax_r.grid(axis='y', alpha=0.3)

    ax_a.set_xticks(x_pos + width)
    ax_a.set_xticklabels(layer_names, rotation=15, ha='right', fontsize=9)
    ax_a.set_ylabel("Area media (km²)", fontsize=13)
    ax_a.set_title(f"Area del cono P{CONE_PCT}", fontsize=13, fontweight='bold')
    ax_a.legend(fontsize=10)
    ax_a.grid(axis='y', alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    #plt.savefig(os.path.join(OUTPUT_DIR, f"comparison_cone_P{CONE_PCT}_by_layer.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_comp)
    #print(f"  Comparacion multi-λ de conos P{CONE_PCT} guardada.")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 7: POLARIZACION POR CAPA Y DENTRO DEL CONO P90            ║
# ╚═══════════════════════════════════════════════════════════════════╝

def _last_scatter_layer(path, layers):
    """
    Determina en que capa ocurrio el ultimo evento de scattering
    de un foton, basandose en su trayectoria.
    El ultimo scattering corresponde al penultimo punto del path
    (el ultimo punto es donde sale del dominio).
    Retorna indice de capa (0..N-1) o -1 si no hubo scattering.
    """
    pts = np.asarray(path)
    if len(pts) < 3:
        # Solo tiene entrada y salida, no hubo scattering
        return -1
    # Penultimo punto = ultimo scattering
    z_scat = pts[-2, 2]
    for li, layer in enumerate(layers):
        if layer['z_bottom'] <= z_scat <= layer['z_top']:
            return li
    return -1


def plot_polarization_per_layer(results_all, wavelengths, max_sample=3000):
    """
    Analisis de polarizacion por capa y dentro del cono P{CONE_PCT}.

    Para cada longitud de onda genera:
    1. DoLP medio por capa (barras) — fotones agrupados por ultima capa
       de scattering, separando esp. adel y retro-esparcidos.
    2. Mapa XY de DoLP dentro del cono P{CONE_PCT} de cada capa (hexbin).
    3. DoLP y AoLP vs distancia radial r dentro del cono (perfil radial).
    4. Resumen comparativo multi-λ: DoLP por capa.
    5. HTML 3D interactivo: trayectorias coloreadas por DoLP dentro de
       cada capa, con el cono P{CONE_PCT} superpuesto.

    Todo se guarda en {wl}nm/polarizacion/
    """
    wl_list = sorted(wavelengths.keys())

    import matplotlib.cm as cm

    try:
        import plotly.graph_objects as go
        has_plotly = True
    except ImportError:
        has_plotly = False

    layer_colors_mpl = ['#CC4444', '#CC9933', '#4488CC', '#7744CC', '#44AA77']
    layer_colors_plotly = [
        ('rgba(255,100,100,{a})', 'rgb(200,60,60)'),
        ('rgba(255,200,80,{a})',  'rgb(200,160,40)'),
        ('rgba(80,160,255,{a})',  'rgb(40,120,200)'),
        ('rgba(160,100,255,{a})', 'rgb(120,60,200)'),
        ('rgba(80,220,160,{a})',  'rgb(40,180,120)'),
    ]

    # ══════════════════════════════════════════════════════════════════
    #  LOOP POR LONGITUD DE ONDA
    # ══════════════════════════════════════════════════════════════════
    # Guardar datos para grafico comparativo multi-λ al final
    dolp_by_layer_wl = {}  # {wl: {li: {'fwd': val, 'back': val}}}

    for wl in wl_list:
        res = results_all[wl]
        paths = res['paths']
        layers = res['layers']
        exit_type = res['exit_type']
        stokes_out = res['stokes_out']
        n_scat = res['n_scatter_events']
        wl_info = wavelengths[wl]
        n_layers = len(layers)
        n_photons = len(paths)

        pol_dir = os.path.join(OUTPUT_DIR, f"{wl}nm", "polarizacion")
        os.makedirs(pol_dir, exist_ok=True)

        # ── Clasificar fotones por ultima capa de scattering ─────────
        last_layer = np.full(n_photons, -1, dtype=int)
        for pi in range(n_photons):
            if n_scat[pi] > 0:
                last_layer[pi] = _last_scatter_layer(paths[pi], layers)

        # ── Clasificar fotones que ATRAVIESAN cada capa ────────────
        # passes_layer[li] = array booleano, True si el fotón tiene
        # al menos un punto dentro de [z_bottom, z_top] de la capa.
        # Usamos z_min y z_max de cada trayectoria para evitar loop lento.
        z_min_per_photon = np.zeros(n_photons)
        z_max_per_photon = np.zeros(n_photons)
        for pi in range(n_photons):
            pts_z = np.asarray(paths[pi])[:, 2]
            z_min_per_photon[pi] = pts_z.min()
            z_max_per_photon[pi] = pts_z.max()

        passes_layer = []
        for li, layer in enumerate(layers):
            z_bot_l = layer['z_bottom']
            z_top_l = layer['z_top']
            # El fotón atraviesa la capa si su rango z se solapa con [z_bot, z_top]
            mask_passes = (z_max_per_photon >= z_bot_l) & (z_min_per_photon <= z_top_l)
            passes_layer.append(mask_passes)

        # ── Calcular DoLP, AoLP, DoCP para todos los fotones ─────────
        I_all = stokes_out[:, 0]
        Q_all = stokes_out[:, 1]
        U_all = stokes_out[:, 2]
        V_all = stokes_out[:, 3]
        safe_I = np.where(np.abs(I_all) > 1e-30, I_all, 1.0)
        dolp_all = np.sqrt(Q_all**2 + U_all**2) / safe_I
        aolp_all = 0.5 * np.degrees(np.arctan2(U_all, Q_all))
        docp_all = np.abs(V_all) / safe_I

        # Posicion de salida (ultimo punto del path)
        exit_xy = np.zeros((n_photons, 2))
        for pi in range(n_photons):
            pts = np.asarray(paths[pi])
            exit_xy[pi] = pts[-1, :2] * 1e-3  # km

        # ── 1. DoLP medio por capa (barras, fwd vs back) ─────────────
        fig_bars, ax_bars = plt.subplots(figsize=(14, 7))
        fig_bars.suptitle(
            f"DoLP medio por capa atravesada — {wl_info['label']}\n"
            f"Todos los fotones que pasan por cada capa (esp. adel vs retro-esparcidos)",
            fontweight='bold', fontsize=15,
        )

        x_pos = np.arange(n_layers)
        width_bar = 0.35
        dolp_fwd_by_layer = []
        dolp_back_by_layer = []
        n_fwd_by_layer = []
        n_back_by_layer = []

        dolp_by_layer_wl[wl] = {}

        for li in range(n_layers):
            # Esp. adel que atraviesan esta capa
            mask_fwd = ((exit_type == 'Esp_adel') & passes_layer[li])
            # Retro-esparcidos que atraviesan esta capa
            mask_back = ((exit_type == 'Esp_atras') & passes_layer[li])

            n_f = int(np.sum(mask_fwd))
            n_b = int(np.sum(mask_back))
            d_f = float(np.mean(dolp_all[mask_fwd])) if n_f > 5 else 0.0
            d_b = float(np.mean(dolp_all[mask_back])) if n_b > 5 else 0.0

            dolp_fwd_by_layer.append(d_f)
            dolp_back_by_layer.append(d_b)
            n_fwd_by_layer.append(n_f)
            n_back_by_layer.append(n_b)
            dolp_by_layer_wl[wl][li] = {'fwd': d_f, 'back': d_b,
                                         'n_fwd': n_f, 'n_back': n_b}

        bars1 = ax_bars.bar(x_pos - width_bar/2, dolp_fwd_by_layer,
                            width_bar, color='mediumseagreen', alpha=0.8,
                            label='Esp. adelante',
                            edgecolor='black', linewidth=0.5)
        bars2 = ax_bars.bar(x_pos + width_bar/2, dolp_back_by_layer,
                            width_bar, color='tomato', alpha=0.8,
                            label='Retro-esparcido',
                            edgecolor='black', linewidth=0.5)

        for i in range(n_layers):
            if dolp_fwd_by_layer[i] > 0:
                ax_bars.text(x_pos[i] - width_bar/2,
                             dolp_fwd_by_layer[i] + 0.005,
                             f'{dolp_fwd_by_layer[i]:.4f}\n(N={n_fwd_by_layer[i]})',
                             ha='center', va='bottom', fontsize=8)
            if dolp_back_by_layer[i] > 0:
                ax_bars.text(x_pos[i] + width_bar/2,
                             dolp_back_by_layer[i] + 0.005,
                             f'{dolp_back_by_layer[i]:.4f}\n(N={n_back_by_layer[i]})',
                             ha='center', va='bottom', fontsize=8)

        layer_names = [L['name'] for L in layers]
        ax_bars.set_xticks(x_pos)
        ax_bars.set_xticklabels(layer_names, rotation=15, ha='right',
                                fontsize=9)
        ax_bars.set_ylabel("DoLP medio", fontsize=13)
        ax_bars.set_title("Grado de polarizacion lineal por capa",
                          fontsize=13, fontweight='bold')
        ax_bars.legend(fontsize=11)
        ax_bars.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        #plt.savefig(os.path.join(pol_dir, f"dolp_per_layer_{wl}nm.png"),
        #            dpi=150, bbox_inches='tight')
        plt.close(fig_bars)

        # ── 2. Mapa XY de DoLP dentro del cono P{CONE_PCT} por capa ─────────
        # Necesito los conos: recalcular r_pct por capa
        fig_map, axes_map = plt.subplots(2, n_layers,
                                          figsize=(5 * n_layers, 10))
        if n_layers == 1:
            axes_map = axes_map[:, np.newaxis]
        fig_map.suptitle(
            f"Polarizacion por capa — {wl_info['label']}\n"
            f"Fila 1: DoLP · Fila 2: AoLP · Todos los fotones que atraviesan la capa",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            z_bot = layer['z_bottom']
            z_top_l = layer['z_top']
            z_bot_km = z_bot * 1e-3
            z_top_km = z_top_l * 1e-3

            # Todos los fotones que atraviesan esta capa
            mask_scat = passes_layer[li]
            n_in = int(np.sum(mask_scat))

            # Calcular cono P{CONE_PCT} para esta capa
            xs_l, ys_l, zs_l = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 20000)

            r_pct_mean = None
            cx_mean = 0.0
            cy_mean = 0.0
            if xs_l is not None and len(xs_l) > 20:
                cx_mean = float(np.median(xs_l))
                cy_mean = float(np.median(ys_l))
                r_from_c = np.sqrt((xs_l - cx_mean)**2 +
                                   (ys_l - cy_mean)**2)
                r_pct_mean = float(np.percentile(r_from_c, CONE_PCT))

            # Filtrar fotones dentro del cono (por posicion de salida)
            if r_pct_mean is not None and n_in > 5:
                exit_r = np.sqrt((exit_xy[mask_scat, 0] - cx_mean)**2 +
                                 (exit_xy[mask_scat, 1] - cy_mean)**2)
                in_cone = exit_r <= r_pct_mean
                idx_scat = np.where(mask_scat)[0]
                idx_cone = idx_scat[in_cone]
                n_cone = len(idx_cone)
            else:
                idx_cone = np.array([], dtype=int)
                n_cone = 0

            # Panel DoLP
            ax_dolp = axes_map[0, li]
            if n_cone > 10 and r_pct_mean is not None:
                x_c = exit_xy[idx_cone, 0] - cx_mean
                y_c = exit_xy[idx_cone, 1] - cy_mean
                d_c = dolp_all[idx_cone]
                lim = r_pct_mean * 1.3
                sc = ax_dolp.scatter(x_c, y_c, c=d_c, cmap='inferno',
                                     s=3, alpha=0.6, vmin=0,
                                     vmax=float(np.percentile(d_c, 95)))
                plt.colorbar(sc, ax=ax_dolp, label='DoLP', shrink=0.8)
                circle = plt.Circle((0, 0), r_pct_mean, fill=False,
                                    color='cyan', lw=1.5, ls='--')
                ax_dolp.add_patch(circle)
                ax_dolp.set_xlim(-lim, lim)
                ax_dolp.set_ylim(-lim, lim)
                ax_dolp.set_aspect('equal')
            else:
                ax_dolp.text(0.5, 0.5, f"N={n_cone}", ha='center',
                             va='center', transform=ax_dolp.transAxes)

            ax_dolp.set_xlabel("Δx (km)", fontsize=9)
            ax_dolp.set_ylabel("Δy (km)", fontsize=9)
            ax_dolp.set_title(f"{layer['name']}\n(N = {n_cone})",
                              fontsize=10, fontweight='bold')
            ax_dolp.tick_params(labelsize=8)

            # Panel AoLP
            ax_aolp = axes_map[1, li]
            if n_cone > 10 and r_pct_mean is not None:
                a_c = aolp_all[idx_cone]
                aolp_ext = max(float(np.percentile(np.abs(a_c), 95)), 1.0)
                sc2 = ax_aolp.scatter(x_c, y_c, c=a_c, cmap='RdBu_r',
                                      s=3, alpha=0.6,
                                      vmin=-aolp_ext, vmax=aolp_ext)
                plt.colorbar(sc2, ax=ax_aolp, label='AoLP (°)',
                             shrink=0.8)
                circle2 = plt.Circle((0, 0), r_pct_mean, fill=False,
                                     color='cyan', lw=1.5, ls='--')
                ax_aolp.add_patch(circle2)
                ax_aolp.set_xlim(-lim, lim)
                ax_aolp.set_ylim(-lim, lim)
                ax_aolp.set_aspect('equal')
            else:
                ax_aolp.text(0.5, 0.5, f"N={n_cone}", ha='center',
                             va='center', transform=ax_aolp.transAxes)

            ax_aolp.set_xlabel("Δx (km)", fontsize=9)
            ax_aolp.set_ylabel("Δy (km)", fontsize=9)
            ax_aolp.set_title(f"AoLP", fontsize=10, fontweight='bold')
            ax_aolp.tick_params(labelsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.savefig(os.path.join(pol_dir,
                    f"polarization_xy_cone_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_map)

        # ── 3. Perfil radial: DoLP y AoLP vs r dentro del cono ───────
        fig_rad, axes_rad = plt.subplots(2, n_layers,
                                          figsize=(5 * n_layers, 9))
        if n_layers == 1:
            axes_rad = axes_rad[:, np.newaxis]
        fig_rad.suptitle(
            f"Perfil radial de polarizacion — {wl_info['label']}\n"
            f"DoLP y |AoLP| vs distancia al eje del haz",
            fontweight='bold', fontsize=15,
        )

        for li, layer in enumerate(layers):
            mask_scat = passes_layer[li]
            n_in = int(np.sum(mask_scat))

            xs_l, ys_l, zs_l = _collect_layer_points(
                paths, layer, max_sample, wl + li * 100 + 21000)

            r_pct_mean = None
            cx_mean = 0.0
            cy_mean = 0.0
            if xs_l is not None and len(xs_l) > 20:
                cx_mean = float(np.median(xs_l))
                cy_mean = float(np.median(ys_l))
                r_from_c = np.sqrt((xs_l - cx_mean)**2 +
                                   (ys_l - cy_mean)**2)
                r_pct_mean = float(np.percentile(r_from_c, CONE_PCT))

            if r_pct_mean is None or n_in < 20:
                for row in range(2):
                    axes_rad[row, li].text(
                        0.5, 0.5, "Insuficientes datos",
                        ha='center', va='center',
                        transform=axes_rad[row, li].transAxes)
                    axes_rad[row, li].set_title(layer['name'], fontsize=10,
                                                fontweight='bold')
                continue

            idx_scat = np.where(mask_scat)[0]
            exit_r = np.sqrt((exit_xy[idx_scat, 0] - cx_mean)**2 +
                             (exit_xy[idx_scat, 1] - cy_mean)**2)
            in_cone = exit_r <= r_pct_mean
            idx_cone = idx_scat[in_cone]
            r_cone = exit_r[in_cone]

            if len(idx_cone) < 10:
                for row in range(2):
                    axes_rad[row, li].text(
                        0.5, 0.5, f"N={len(idx_cone)}",
                        ha='center', va='center',
                        transform=axes_rad[row, li].transAxes)
                    axes_rad[row, li].set_title(layer['name'], fontsize=10,
                                                fontweight='bold')
                continue

            # Bins radiales
            r_bins = np.linspace(0, r_pct_mean, 12)
            r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])

            dolp_means = np.zeros(len(r_centers))
            aolp_means = np.zeros(len(r_centers))
            docp_means = np.zeros(len(r_centers))
            counts_r = np.zeros(len(r_centers))

            for ri in range(len(r_centers)):
                m = (r_cone >= r_bins[ri]) & (r_cone < r_bins[ri + 1])
                nr = int(np.sum(m))
                if nr > 3:
                    dolp_means[ri] = np.mean(dolp_all[idx_cone[m]])
                    aolp_means[ri] = np.mean(np.abs(aolp_all[idx_cone[m]]))
                    docp_means[ri] = np.mean(docp_all[idx_cone[m]])
                    counts_r[ri] = nr

            valid_r = counts_r > 3

            # DoLP vs r
            ax_d = axes_rad[0, li]
            if np.any(valid_r):
                ax_d.plot(r_centers[valid_r], dolp_means[valid_r],
                          'o-', color=wl_info['color'], lw=2, markersize=5)
                ax_d.axvline(r_pct_mean, color='gray', lw=0.8, ls=':',
                             label=f'r_P{CONE_PCT} = {r_pct_mean:.3f} km')
                # DoLP medio global en la capa
                dolp_mean_global = float(np.mean(dolp_all[idx_cone]))
                ax_d.axhline(dolp_mean_global, color=wl_info['color'],
                             lw=0.8, ls='--', alpha=0.5,
                             label=f'media = {dolp_mean_global:.4f}')
            ax_d.set_xlabel("r desde eje (km)", fontsize=10)
            ax_d.set_ylabel("DoLP medio", fontsize=10)
            ax_d.set_title(f"{layer['name']}", fontsize=10,
                           fontweight='bold')
            ax_d.legend(fontsize=8)
            ax_d.grid(True, alpha=0.3)

            # |AoLP| vs r
            ax_a = axes_rad[1, li]
            if np.any(valid_r):
                ax_a.plot(r_centers[valid_r], aolp_means[valid_r],
                          's-', color=wl_info['color'], lw=2, markersize=5)
                ax_a.axvline(r_pct_mean, color='gray', lw=0.8, ls=':')
            ax_a.set_xlabel("r desde eje (km)", fontsize=10)
            ax_a.set_ylabel("|AoLP| medio (°)", fontsize=10)
            ax_a.set_title("Angulo de polarizacion", fontsize=10,
                           fontweight='bold')
            ax_a.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.savefig(os.path.join(pol_dir,
                    f"polarization_radial_profile_{wl}nm.png"),
                    dpi=150, bbox_inches='tight')
        plt.close(fig_rad)

        # ── 4. Stokes por capa: histogramas Q/I, U/I, V/I ──
        #    Separados por tipo de salida: esparcidos adelante y retro-esparcidos
        stk_labels = ['Q/I', 'U/I', 'V/I']
        stk_indices = [1, 2, 3]

        exit_categories = [
            ('Esp_adel',  'Esparcidos hacia adelante', 'mediumseagreen', 'stokes_fwd'),
            ('Esp_atras', 'Retro-esparcidos',          'tomato',         'stokes_back'),
        ]

        for exit_key, exit_label, exit_color, file_suffix in exit_categories:
            fig_stk, axes_stk = plt.subplots(3, n_layers,
                                              figsize=(4.5 * n_layers, 10))
            if n_layers == 1:
                axes_stk = axes_stk[:, np.newaxis]
            fig_stk.suptitle(
                f"Parametros de Stokes normalizados por capa — {exit_label}\n"
                f"{wl_info['label']} — Fotones que atraviesan la capa",
                fontweight='bold', fontsize=15,
            )

            for li, layer in enumerate(layers):
                # Fotones de este tipo de salida que atraviesan esta capa
                if exit_key == 'Esp_adel':
                    mask_exit = (exit_type == 'Esp_adel') & (n_scat > 0)
                else:
                    mask_exit = (exit_type == 'Esp_atras')
                mask_scat = passes_layer[li] & mask_exit
                idx_scat = np.where(mask_scat)[0]

                # Fallback: si no hay suficientes esparcidos, incluir
                # transmitidos directamente (n_scat==0) para no dejar
                # paneles vacios
                used_fallback = False
                if len(idx_scat) < 10 and exit_key == 'Esp_adel':
                    mask_all_fwd = (exit_type == 'Esp_adel') & passes_layer[li]
                    idx_scat = np.where(mask_all_fwd)[0]
                    used_fallback = True

                for si, (slbl, sidx) in enumerate(zip(stk_labels, stk_indices)):
                    ax = axes_stk[si, li]
                    if len(idx_scat) < 10:
                        ax.text(0.5, 0.5, f"N={len(idx_scat)}",
                                ha='center', va='center',
                                transform=ax.transAxes)
                        if si == 0:
                            ax.set_title(f"{layer['name']}\n(N={len(idx_scat)})",
                                         fontsize=10, fontweight='bold')
                        continue

                    vals = stokes_out[idx_scat, sidx] / safe_I[idx_scat]
                    hist_color = 'gold' if used_fallback else exit_color
                    ax.hist(vals, bins=50, color=hist_color, alpha=0.7,
                            edgecolor='black', linewidth=0.3)
                    mean_v = np.mean(vals)
                    std_v = np.std(vals)
                    ax.axvline(mean_v, color='red', lw=1.5, ls='--',
                               label=f'media={mean_v:.4f}')
                    ax.axvline(mean_v + std_v, color='blue', lw=1, ls=':',
                               alpha=0.6, label=f'std={std_v:.4f}')
                    ax.axvline(mean_v - std_v, color='blue', lw=1, ls=':',
                               alpha=0.6)
                    ax.set_xlabel(slbl, fontsize=10)
                    if li == 0:
                        ax.set_ylabel("Conteo", fontsize=10)
                    if si == 0:
                        fallback_tag = " [+trans]" if used_fallback else ""
                        ax.set_title(
                            f"{layer['name']}\n(N={len(idx_scat)}{fallback_tag})",
                            fontsize=10, fontweight='bold')
                    ax.legend(fontsize=7)
                    ax.tick_params(labelsize=8)
                    ax.grid(True, alpha=0.3)

            plt.tight_layout(rect=[0, 0, 1, 0.91])
            plt.savefig(os.path.join(pol_dir,
                        f"{file_suffix}_{wl}nm.png"),
                        dpi=150, bbox_inches='tight')
            plt.close(fig_stk)

        # ── 5. HTML 3D: trayectorias coloreadas por DoLP con cono ────
        if has_plotly:
            for li, layer in enumerate(layers):
                mask_scat = passes_layer[li]
                idx_scat = np.where(mask_scat)[0]
                if len(idx_scat) < 10:
                    continue

                xs_l, ys_l, zs_l = _collect_layer_points(
                    paths, layer, max_sample, wl + li * 100 + 23000)
                r_pct_mean = None
                cx_mean = cy_mean = 0.0
                if xs_l is not None and len(xs_l) > 20:
                    cx_mean = float(np.median(xs_l))
                    cy_mean = float(np.median(ys_l))
                    r_from_c = np.sqrt((xs_l - cx_mean)**2 +
                                       (ys_l - cy_mean)**2)
                    r_pct_mean = float(np.percentile(r_from_c, CONE_PCT))

                # Cono P{CONE_PCT}
                z_bot_km = layer['z_bottom'] * 1e-3
                z_top_km = layer['z_top'] * 1e-3
                n_sl = max(10, int((z_top_km - z_bot_km) / 0.5))
                n_sl = min(n_sl, 50)

                if xs_l is not None and len(xs_l) > 20:
                    z_mids_c, r_pct_arr, cx_arr, cy_arr, _ = \
                        _compute_layer_cone(xs_l, ys_l, zs_l,
                                            z_bot_km, z_top_km, n_sl)
                else:
                    continue

                fig = go.Figure()

                # Cono P{CONE_PCT} como superficie
                n_phi = 36
                phi_arr = np.linspace(0, 2 * np.pi, n_phi + 1)

                valid_c = (np.isfinite(r_pct_arr) &
                           np.isfinite(cx_arr) &
                           np.isfinite(cy_arr))
                if np.sum(valid_c) >= 3:
                    zv = z_mids_c[valid_c]
                    rv = r_pct_arr[valid_c]
                    cxv = cx_arr[valid_c]
                    cyv = cy_arr[valid_c]
                    nz = len(zv)
                    nphi = len(phi_arr)
                    Xc = np.zeros((nz, nphi))
                    Yc = np.zeros((nz, nphi))
                    Zc = np.zeros((nz, nphi))
                    for i in range(nz):
                        Xc[i, :] = cxv[i] + rv[i] * np.cos(phi_arr)
                        Yc[i, :] = cyv[i] + rv[i] * np.sin(phi_arr)
                        Zc[i, :] = zv[i]
                    I_t, J_t, K_t = [], [], []
                    for i in range(nz - 1):
                        for j in range(nphi - 1):
                            p00 = i * nphi + j
                            p01 = i * nphi + j + 1
                            p10 = (i + 1) * nphi + j
                            p11 = (i + 1) * nphi + j + 1
                            I_t.extend([p00, p00])
                            J_t.extend([p01, p10])
                            K_t.extend([p10, p11])

                    rgba_t = layer_colors_plotly[li % len(layer_colors_plotly)][0]
                    fig.add_trace(go.Mesh3d(
                        x=Xc.flatten(), y=Yc.flatten(), z=Zc.flatten(),
                        i=I_t, j=J_t, k=K_t,
                        color=rgba_t.format(a=0.18),
                        opacity=0.18,
                        name=f'Cono P{CONE_PCT}',
                        showlegend=True, hoverinfo='name',
                        flatshading=True,
                    ))

                # Trayectorias coloreadas por DoLP
                n_show = min(1500, len(idx_scat))
                rng_p = np.random.default_rng(wl + li * 100 + 24000)
                sel_p = rng_p.choice(idx_scat, size=n_show, replace=False)

                # Escala de color DoLP
                dolp_sel = dolp_all[sel_p]
                dolp_p95 = float(np.percentile(dolp_sel, 95))
                if dolp_p95 < 1e-6:
                    dolp_p95 = 1.0

                cmap_inferno = cm.get_cmap('inferno')

                for pi in sel_p:
                    segs = _extract_segments_in_layer(
                        paths[pi], layer['z_bottom'], layer['z_top'])
                    d_val = dolp_all[pi]
                    # Normalizar 0..1
                    d_norm = min(d_val / dolp_p95, 1.0)
                    rgba_c = cmap_inferno(d_norm)
                    col_str = (f'rgba({int(rgba_c[0]*255)},'
                               f'{int(rgba_c[1]*255)},'
                               f'{int(rgba_c[2]*255)},0.5)')
                    for seg in segs:
                        fig.add_trace(go.Scatter3d(
                            x=seg[:, 0] * 1e-3, y=seg[:, 1] * 1e-3,
                            z=seg[:, 2] * 1e-3,
                            mode='lines',
                            line=dict(color=col_str, width=1.3),
                            showlegend=False, hoverinfo='skip',
                        ))

                # Rango XY ajustado al cono
                r_pct_max = float(np.nanmax(r_pct_arr[valid_c])) if np.any(valid_c) else 1.0
                cx_mid = float(np.nanmean(cx_arr[valid_c])) if np.any(valid_c) else 0.0
                cy_mid = float(np.nanmean(cy_arr[valid_c])) if np.any(valid_c) else 0.0
                xy_margin = r_pct_max * 1.4

                fig.update_layout(
                    title=(f"Polarizacion (DoLP) en {layer['name']} — "
                           f"{wl_info['label']}<br>"
                           f"Color = DoLP (0 → negro, "
                           f"{dolp_p95:.4f} → amarillo) · "
                           f"Cono P{CONE_PCT} semitransparente"),
                    scene=dict(
                        xaxis_title="x (km)", yaxis_title="y (km)",
                        zaxis_title="z (km)", aspectmode='data',
                        xaxis=dict(range=[cx_mid - xy_margin,
                                          cx_mid + xy_margin]),
                        yaxis=dict(range=[cy_mid - xy_margin,
                                          cy_mid + xy_margin]),
                        zaxis=dict(range=[z_bot_km, z_top_km]),
                    ),
                    width=1100, height=850,
                )

                safe_name = (layer['name'].split('(')[0].strip()
                             .replace(' ', '_'))
                out_path = os.path.join(
                    pol_dir,
                    f"polarization_3D_layer{li+1}_{safe_name}_{wl}nm.html")
                fig.write_html(out_path, include_plotlyjs=True)

        print(f"  Polarizacion por capa para {wl_info['label']} guardada.")

        # ── 6. Evolución de DoLP/AoLP por capa — fotones que llegan al suelo ──
        # Usa stokes_at_layer_bottom: Stokes al cruzar el fondo de cada capa
        stokes_lb = res.get('stokes_at_layer_bottom', None)
        if stokes_lb is not None:
            # Solo fotones Esp_adel (llegaron al suelo)
            mask_ground = (exit_type == 'Esp_adel')
            n_ground = int(np.sum(mask_ground))

            if n_ground > 10:
                fig_evol, (ax_evol_d, ax_evol_a) = plt.subplots(
                    1, 2, figsize=(14, 7))
                fig_evol.suptitle(
                    f"Evolucion de polarizacion por capa — {wl_info['label']}\n"
                    f"Fotones que alcanzan el suelo (N = {n_ground:,})\n"
                    f"Stokes registrado al cruzar el fondo de cada capa",
                    fontweight='bold', fontsize=13,
                )

                layer_names_short = []
                dolp_medians = []
                dolp_q25 = []
                dolp_q75 = []
                aolp_medians = []
                aolp_q25 = []
                aolp_q75 = []
                n_valid_per_layer = []

                for li_ev in range(n_layers):
                    S_lb = stokes_lb[mask_ground, li_ev, :]  # (N_ground, 4)
                    # Fotones que efectivamente cruzaron esta capa (no NaN)
                    valid = np.isfinite(S_lb[:, 0]) & (np.abs(S_lb[:, 0]) > 1e-30)
                    n_v = int(np.sum(valid))
                    n_valid_per_layer.append(n_v)

                    lname = layers[li_ev]['name']
                    layer_names_short.append(lname)

                    if n_v > 5:
                        I_lb = S_lb[valid, 0]
                        Q_lb = S_lb[valid, 1]
                        U_lb = S_lb[valid, 2]
                        safe_I_lb = np.where(np.abs(I_lb) > 1e-30, I_lb, 1.0)
                        dolp_lb = np.sqrt(Q_lb**2 + U_lb**2) / safe_I_lb
                        aolp_lb = 0.5 * np.degrees(np.arctan2(U_lb, Q_lb))

                        dolp_medians.append(np.median(dolp_lb))
                        dolp_q25.append(np.percentile(dolp_lb, 25))
                        dolp_q75.append(np.percentile(dolp_lb, 75))
                        aolp_medians.append(np.median(np.abs(aolp_lb)))
                        aolp_q25.append(np.percentile(np.abs(aolp_lb), 25))
                        aolp_q75.append(np.percentile(np.abs(aolp_lb), 75))
                    else:
                        dolp_medians.append(np.nan)
                        dolp_q25.append(np.nan)
                        dolp_q75.append(np.nan)
                        aolp_medians.append(np.nan)
                        aolp_q25.append(np.nan)
                        aolp_q75.append(np.nan)

                # Agregar el estado final (stokes_out) como punto extra
                layer_names_short.append('Salida\n(suelo)')
                dolp_final = dolp_all[mask_ground]
                aolp_final = np.abs(aolp_all[mask_ground])
                n_valid_per_layer.append(n_ground)
                dolp_medians.append(np.median(dolp_final))
                dolp_q25.append(np.percentile(dolp_final, 25))
                dolp_q75.append(np.percentile(dolp_final, 75))
                aolp_medians.append(np.median(aolp_final))
                aolp_q25.append(np.percentile(aolp_final, 25))
                aolp_q75.append(np.percentile(aolp_final, 75))

                x_ev = np.arange(len(layer_names_short))
                col_wl = wl_info['color']

                # DoLP evolution
                dolp_m = np.array(dolp_medians)
                dolp_lo = np.array(dolp_q25)
                dolp_hi = np.array(dolp_q75)
                valid_ev = np.isfinite(dolp_m)
                ax_evol_d.fill_between(x_ev[valid_ev], dolp_lo[valid_ev],
                                       dolp_hi[valid_ev],
                                       color=col_wl, alpha=0.2,
                                       label='IQR (P25–P75)')
                ax_evol_d.plot(x_ev[valid_ev], dolp_m[valid_ev], 'o-',
                               color=col_wl, lw=2.5, markersize=8,
                               label='Mediana')
                for xi in x_ev[valid_ev]:
                    ax_evol_d.annotate(
                        f'{dolp_m[xi]:.4f}\n(N={n_valid_per_layer[xi]:,})',
                        (xi, dolp_m[xi]), textcoords='offset points',
                        xytext=(0, 12), ha='center', fontsize=7)
                ax_evol_d.set_xticks(x_ev)
                ax_evol_d.set_xticklabels(layer_names_short, rotation=20,
                                          ha='right', fontsize=8)
                ax_evol_d.set_ylabel('DoLP', fontsize=12)
                ax_evol_d.set_title('Grado de polarizacion lineal', fontsize=12,
                                    fontweight='bold')
                ax_evol_d.legend(fontsize=9)
                ax_evol_d.grid(True, alpha=0.3)

                # AoLP evolution
                aolp_m = np.array(aolp_medians)
                aolp_lo = np.array(aolp_q25)
                aolp_hi = np.array(aolp_q75)
                ax_evol_a.fill_between(x_ev[valid_ev], aolp_lo[valid_ev],
                                       aolp_hi[valid_ev],
                                       color=col_wl, alpha=0.2,
                                       label='IQR (P25–P75)')
                ax_evol_a.plot(x_ev[valid_ev], aolp_m[valid_ev], 's-',
                               color=col_wl, lw=2.5, markersize=8,
                               label='Mediana')
                for xi in x_ev[valid_ev]:
                    ax_evol_a.annotate(
                        f'{aolp_m[xi]:.1f}°',
                        (xi, aolp_m[xi]), textcoords='offset points',
                        xytext=(0, 12), ha='center', fontsize=7)
                ax_evol_a.set_xticks(x_ev)
                ax_evol_a.set_xticklabels(layer_names_short, rotation=20,
                                          ha='right', fontsize=8)
                ax_evol_a.set_ylabel('|AoLP| (°)', fontsize=12)
                ax_evol_a.set_title('Angulo de polarizacion lineal',
                                    fontsize=12, fontweight='bold')
                ax_evol_a.legend(fontsize=9)
                ax_evol_a.grid(True, alpha=0.3)

                plt.tight_layout(rect=[0, 0, 1, 0.88])
                #plt.savefig(os.path.join(pol_dir,
                #           f"polarization_evolution_{wl}nm.png"),
                #            dpi=150, bbox_inches='tight')
                plt.close(fig_evol)

    # ── 7. Grafico comparativo multi-λ: DoLP por capa ────────────────
    ref_layers = results_all[wl_list[0]]['layers']
    layer_names = [L['name'] for L in ref_layers]
    n_layers = len(layer_names)
    n_wl = len(wl_list)

    fig_comp, (ax_fwd, ax_back) = plt.subplots(1, 2, figsize=(16, 7))
    fig_comp.suptitle(
        "DoLP medio por capa — Comparacion multi-λ\n"
        "Todos los fotones que atraviesan cada capa",
        fontweight='bold', fontsize=15,
    )

    x_pos = np.arange(n_layers)
    width_bar = 0.25

    for wi, wl in enumerate(wl_list):
        wl_info = wavelengths[wl]
        dolp_fwd = [dolp_by_layer_wl[wl].get(li, {}).get('fwd', 0)
                    for li in range(n_layers)]
        dolp_back = [dolp_by_layer_wl[wl].get(li, {}).get('back', 0)
                     for li in range(n_layers)]

        ax_fwd.bar(x_pos + wi * width_bar, dolp_fwd, width_bar,
                   color=wl_info['color'], alpha=0.8,
                   label=wl_info['label'],
                   edgecolor='black', linewidth=0.5)
        ax_back.bar(x_pos + wi * width_bar, dolp_back, width_bar,
                    color=wl_info['color'], alpha=0.8,
                    label=wl_info['label'],
                    edgecolor='black', linewidth=0.5)

    ax_fwd.set_xticks(x_pos + width_bar)
    ax_fwd.set_xticklabels(layer_names, rotation=15, ha='right', fontsize=9)
    ax_fwd.set_ylabel("DoLP medio", fontsize=13)
    ax_fwd.set_title("Esp. adel (excluye trans)", fontsize=13,
                     fontweight='bold')
    ax_fwd.legend(fontsize=10)
    ax_fwd.grid(axis='y', alpha=0.3)

    ax_back.set_xticks(x_pos + width_bar)
    ax_back.set_xticklabels(layer_names, rotation=15, ha='right', fontsize=9)
    ax_back.set_ylabel("DoLP medio", fontsize=13)
    ax_back.set_title("Retro-esparcidos", fontsize=13, fontweight='bold')
    ax_back.legend(fontsize=10)
    ax_back.grid(axis='y', alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    #plt.savefig(os.path.join(OUTPUT_DIR,
    #            "comparison_dolp_per_layer.png"),
    #            dpi=150, bbox_inches='tight')
    plt.close(fig_comp)
    #print("  Comparacion multi-λ de DoLP por capa guardada.")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   ORGANIZACION DE RESULTADOS EN SUBCARPETAS                       ║
# ╚═══════════════════════════════════════════════════════════════════╝

def _organize_results_in_subfolders(output_dir, wl_list):
    """
    Mueve archivos existentes en cada carpeta {wl}nm/ a subcarpetas
    tematicas para mejor organizacion.
    """
    import shutil

    subfolder_rules = [
        # (patron en nombre de archivo, subcarpeta destino)
        ('MC_trajectories_3D',   'trayectorias'),
        ('MC_3D_esp_adel',       'trayectorias'),
        ('MC_3D_backscattered',  'trayectorias'),
        ('MC_3D_lateral',        'trayectorias'),
        ('MC_3D_absorbed',       'trayectorias'),
        ('MC_3D_layer',          'trayectorias'),
        ('trajectories_per_layer', 'trayectorias'),
        ('cone_3D_',             'conos'),
        ('cone_profile_',       'conos'),
        ('cone_area_',          'conos'),
        ('cone_xy_',            'conos'),
        ('beam_envelope_3D',     'concentracion'),
        ('beam_concentration',   'concentracion'),
        ('beam_xy_density',      'concentracion'),
        ('beam_radial',          'concentracion'),
        ('beam_rms',             'concentracion'),
        ('polarization',         'polarizacion'),
        ('MC_polarization',      'polarizacion'),
        ('dolp_per_layer',       'polarizacion'),
        ('stokes_per_layer',     'polarizacion'),
        ('exit_distribution',    'distribucion_salida'),
        ('projected_exit',       'distribucion_salida'),
    ]

    for wl in wl_list:
        wl_dir = os.path.join(output_dir, f"{wl}nm")
        if not os.path.isdir(wl_dir):
            continue

        # Crear subcarpetas
        for _, subfolder in subfolder_rules:
            os.makedirs(os.path.join(wl_dir, subfolder), exist_ok=True)

        # Mover archivos
        for fname in os.listdir(wl_dir):
            fpath = os.path.join(wl_dir, fname)
            if not os.path.isfile(fpath):
                continue  # es un directorio, saltar

            for pattern, subfolder in subfolder_rules:
                if pattern in fname:
                    dest = os.path.join(wl_dir, subfolder, fname)
                    if not os.path.exists(dest):
                        shutil.move(fpath, dest)
                    break

    print("  Resultados organizados en subcarpetas.")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                    ║
# ╚═══════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":

    # ── Configuración AERONET ─────────────────────────────────────
    # Cargar AOD desde archivo AERONET de Madrid (si existe)
    aeronet_aod_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "datos_aeronet", "Madrid_AOD_L2.csv")
    if os.path.isfile(aeronet_aod_file):
        aeronet_cfg = parse_aeronet_aod(aeronet_aod_file)
    else:
        print("  Archivo AERONET no encontrado, usando valores por defecto.")
        aeronet_cfg = copy.deepcopy(AERONET_CONFIG)

    # Si se tiene archivo de inversiones AERONET (SSA, n, r_eff), descomentar:
    # aeronet_cfg = parse_aeronet_inversion("datos_aeronet/inversiones.csv")

    # ── Banner ────────────────────────────────────────────────────
    print("=" * 70)
    print(f"  {'SIMULACION MONTE CARLO MULTI-λ — CINCO CAPAS + AERONET':^66}")
    print("=" * 70)
    print(f"  Sitio AERONET       : {aeronet_cfg['site_name']}")
    print(f"  Longitudes de onda  : {sorted(WAVELENGTHS.keys())} nm")
    print(f"  Fuente              : z = {Z_SOURCE/1000:.0f} km")
    print(f"  Angulo cenital solar: {SOLAR_ZENITH_DEG}°")
    print(f"  Angulo azimutal     : {SOLAR_AZIMUTH_DEG}°")
    print(f"  N fotones (por λ)   : {N_PHOTONS}")
    print(f"  Max scatterings     : {MAX_SCATTERS}")
    print()

    for wl in sorted(WAVELENGTHS.keys()):
        aero = aeronet_cfg[wl]
        print(f"  --- λ = {wl} nm ({WAVELENGTHS[wl]['label']}) ---")
        print(f"      AOD columnar    : {aero['aod_column']:.3f}")
        print(f"      SSA             : {aero['ssa']:.3f}")
        print(f"      n               : {aero['n_real']:.3f} + {aero['n_imag']:.4f}j")
        print(f"      r_eff           : {aero['r_eff']*1e6:.2f} um")
        rayleigh_scale = (550.0 / wl) ** 4
        print(f"      Rayleigh scale  : {rayleigh_scale:.3f}x (vs 550 nm)")
        print()
    print("=" * 70)

    # ── Loop sobre longitudes de onda ─────────────────────────────
    results_all = {}

    for wl_nm in sorted(WAVELENGTHS.keys()):
        wl_info = WAVELENGTHS[wl_nm]
        print(f"\n{'─'*70}")
        print(f"  SIMULANDO: {wl_info['label']}")
        print(f"{'─'*70}")

        # Construir capas para esta λ
        layers = build_layers_for_wavelength(wl_nm, aeronet_cfg)

        # Imprimir resumen de capas
        for i, layer in enumerate(layers):
            thickness = layer['z_top'] - layer['z_bottom']
            tau = thickness * layer['mu_ext']
            print(f"  Capa {i+1}: {layer['name']:35s}  "
                  f"mu_ext={layer['mu_ext']*1e3:.6f} km⁻¹  "
                  f"tau={tau:.6f}  mfp={layer['mfp']/1000:.1f} km")

        tau_total = sum((L['z_top'] - L['z_bottom']) * L['mu_ext'] for L in layers)
        print(f"  {'Profundidad optica total':35s}  tau={tau_total:.6f}")

        # Ejecutar simulación MC
        result = run_monte_carlo_multilayer(
            layers            = layers,
            z_source          = Z_SOURCE,
            xy_limit          = XY_LIMIT,
            x_source          = X_SOURCE,
            y_source          = Y_SOURCE,
            n_photons         = N_PHOTONS,
            max_scatters      = MAX_SCATTERS,
            seed              = SEED,
            Ntheta            = NTHETA,
            solar_zenith_deg  = SOLAR_ZENITH_DEG,
            solar_azimuth_deg = SOLAR_AZIMUTH_DEG,
        )

        (paths, exit_type, stats, layers_out, stokes_out,
         direction_out, n_scat, absorbed_layer,
         stokes_at_layer_bottom) = result

        results_all[wl_nm] = {
            'paths': paths,
            'exit_type': exit_type,
            'stats': stats,
            'layers': layers_out,
            'stokes_out': stokes_out,
            'direction': direction_out,
            'n_scatter_events': n_scat,
            'absorbed_layer': absorbed_layer,
            'stokes_at_layer_bottom': stokes_at_layer_bottom,
        }

        # Estadísticas
        print(f"\n  Estadisticas para λ = {wl_nm} nm:")
        for k, v in stats.items():
            print(f"    {k}: {v}")

    # ── Plots comparativos ────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  {'GENERANDO PLOTS COMPARATIVOS':^66}")
    print(f"{'='*70}")

    # 1. Profundidades ópticas por capa
    plot_comparison_optical_depths(results_all, WAVELENGTHS)

    # 2. Funciones de fase comparadas
    plot_comparison_phase_functions(results_all, WAVELENGTHS)

    # 3. Estadísticas de salida comparadas
    plot_comparison_exit_stats(results_all, WAVELENGTHS, N_PHOTONS)

    # 4. Absorción por capa comparada
    plot_comparison_absorption_by_layer(results_all, WAVELENGTHS, N_PHOTONS)

    # 5. Distribución angular de salida comparada
    plot_comparison_exit_angles(results_all, WAVELENGTHS, N_PHOTONS)

    # 5b. CDF de funciones de fase (aerosoles y aire)
    plot_cdf_phase_functions(results_all, WAVELENGTHS)

    # 5c. Distribución angular detallada de retro-esparcidos
    #plot_backscatter_angular_distribution(results_all, WAVELENGTHS, N_PHOTONS)

    # 5d. Distribución angular proyectada (θ_x, θ_y) — 3λ combinadas
    plot_projected_exit_angles_combined(results_all, WAVELENGTHS)

    # 5e. Distribución angular proyectada — individual por λ
    plot_projected_exit_angles_individual(results_all, WAVELENGTHS)

    # 5f. Distribución espacial de salida (hexbin)
    plot_exit_distribution_hexbin(results_all, WAVELENGTHS)

    # 5g. Distribucion XY: esparcidos adelante vs retro-esparcidos (3×2)
    plot_exit_xy_fwd_vs_back(results_all, WAVELENGTHS)

    # 6. Polarización vs longitud de onda
    plot_comparison_polarization(results_all, WAVELENGTHS)

    # 7. Elementos de la matriz de fase (Mueller)
    plot_mueller_matrix_elements(results_all, WAVELENGTHS)

    # 8. Trayectorias por capa individual
    plot_trajectories_per_layer(results_all, WAVELENGTHS, max_paths=500)

    # 9. Concentracion del haz y distribucion radial
    plot_beam_concentration(results_all, WAVELENGTHS, N_PHOTONS)

    # 10. Concentracion del haz — zoom al nucleo denso
    plot_beam_concentration_zoomed(results_all, WAVELENGTHS, N_PHOTONS)

    # 11. Envolvente 3D del haz (cono/embudo interactivo)
    save_beam_envelope_3d_html(results_all, WAVELENGTHS)

    # 12. Conos P90 por capa individual (camino optico)
    plot_cone_per_layer(results_all, WAVELENGTHS)

    # 13. Polarizacion por capa y dentro del cono P90
    plot_polarization_per_layer(results_all, WAVELENGTHS)

    # 14. Trayectorias 3D combinadas (todas las λ en un solo HTML)
    ref_layers = results_all[sorted(WAVELENGTHS.keys())[0]]['layers']
    save_3d_combined_html(
        results_all, WAVELENGTHS, ref_layers, Z_SOURCE,
        max_paths_per_wl=800,
        output_path=os.path.join(OUTPUT_DIR, "MC_trajectories_3D_combined.html"),
    )

    # 14b. Trayectorias 3D + conos P90 — versión estática PNG (pocos fotones)
    #      Genera: combinado + uno por cada tipo de salida
    save_3d_combined_png(
        results_all, WAVELENGTHS, ref_layers, Z_SOURCE,
        n_photons_total=20, seed=SEED,
        output_dir=OUTPUT_DIR,
    )



    # ── Plots individuales por longitud de onda ───────────────────
    import MC_cinco_capas as mcc

    for wl_nm in sorted(WAVELENGTHS.keys()):
        wl_info = WAVELENGTHS[wl_nm]
        res = results_all[wl_nm]

        print(f"\n  Plots individuales para {wl_info['label']}...")

        # Crear subdirectorio
        wl_dir = os.path.join(OUTPUT_DIR, f"{wl_nm}nm")
        os.makedirs(wl_dir, exist_ok=True)

        # Temporalmente cambiar OUTPUT_DIR del módulo importado
        original_outdir = mcc.OUTPUT_DIR
        mcc.OUTPUT_DIR = wl_dir

        # Trayectorias 3D (PNG estático via matplotlib)
        plot_3d_trajectories_multilayer(
            res['paths'], res['exit_type'], res['layers'], Z_SOURCE,
            xy_limit=XY_LIMIT, max_paths_to_plot=2000,
            title=f"Monte Carlo — {wl_info['label']}",
            alpha=0.5, lw=0.7,
        )
        plt.close('all')

        # Trayectorias 3D interactivas (HTML con plotly) — todas juntas
        save_3d_trajectories_html(
            res['paths'], res['exit_type'], res['layers'], Z_SOURCE,
            max_paths_to_plot=2000,
            title=f"Monte Carlo 3D — {wl_info['label']}",
            output_path=os.path.join(wl_dir, f"MC_trajectories_3D_{wl_nm}nm.html"),
        )

        # Trayectorias 3D separadas por tipo de salida
        print(f"  HTMLs por tipo de salida para {wl_info['label']}:")
        save_3d_by_exit_type(
            res['paths'], res['exit_type'], res['layers'], Z_SOURCE,
            max_paths=2000, wl_label=wl_info['label'], wl_dir=wl_dir,
        )

        # Mapas de polarización (excluye trans)
        plot_polarization_maps_multilayer(
            res['paths'], res['exit_type'], res['stokes_out'], res['layers'],
            n_scatter_events=res['n_scatter_events'],
            model_label=wl_info['label'],
        )
        plt.close('all')

        # Polarización interactiva (HTML con plotly)
        save_polarization_interactive_html(
            res['paths'], res['exit_type'], res['stokes_out'],
            res['n_scatter_events'], res['layers'],
            wl_label=wl_info['label'], wl_dir=wl_dir,
        )

        # Mapas estáticos de Stokes Q/I, U/I, V/I (PNG)
        save_stokes_maps_png(
            res['paths'], res['exit_type'], res['stokes_out'],
            res['n_scatter_events'], res['layers'],
            wl_label=wl_info['label'], wl_dir=wl_dir,
        )

        # Restaurar OUTPUT_DIR
        mcc.OUTPUT_DIR = original_outdir

    # ── Organizar resultados en subcarpetas ──────────────────────
    print(f"\n  Organizando resultados en subcarpetas...")
    _organize_results_in_subfolders(OUTPUT_DIR, sorted(WAVELENGTHS.keys()))

    print(f"\nTodos los resultados guardados en: {OUTPUT_DIR}")
    print("  Estructura de carpetas por longitud de onda:")
    print("    {wl}nm/")
    print("      ├── trayectorias/   (3D completas, por capa, por tipo)")
    print(f"      ├── conos/          (cono P{CONE_PCT} por capa, perfiles, areas)")
    print("      ├── concentracion/  (envolvente 3D, densidad XY, RMS)")
    print("      ├── polarizacion/   (DoLP, AoLP, Stokes)")
    print("      └── distribucion_salida/ (hexbin, angulos proyectados)")
    print("  Figuras 3D interactivas (.html) se abren en cualquier navegador.")
