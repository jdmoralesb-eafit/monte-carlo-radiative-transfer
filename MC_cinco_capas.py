"""
Simulación Monte Carlo polarizada de scattering atmosférico
en cinco capas atmosféricas (0–85 km).

Capa 1 — Capa límite        (0–2 km):   Solo aerosoles (Mie)
Capa 2 — Troposfera libre   (2–6 km):   Mixto (Rayleigh + Mie)
Capa 3 — Troposfera alta    (6–12 km):  Solo Rayleigh (molecular)
Capa 4 — Estratósfera       (12–50 km): Solo Rayleigh (molecular, aire)
Capa 5 — Mesósfera          (50–85 km): Solo Rayleigh (molecular, aire)

Los fotones entran desde z = 90 km viajando hacia abajo,
simulando radiación solar descendente.

Reutiliza toda la física de MC_scattering_con_absorcion.py.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# ── Importar física y helpers del módulo existente ─────────────────────
from MC_scattering_con_absorcion import (
    # Mie
    mie_phase_function,
    mie_mueller_matrix_grid,
    # Rayleigh
    rayleigh_phase_function,
    rayleigh_phase_matrix,
    # Polarización
    stokes_rotation_matrix,
    init_polarization_basis,
    apply_mueller_scattering,
    # MC helpers
    build_cdf,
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
                          "MC_cinco_capas_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════
#  DEFINICIÓN DE CAPAS — ATMÓSFERA (0–85 km)
# ═════════════════════════════════════════════════════════════════════
# Ordenadas de abajo (suelo) hacia arriba (mesopausa).
# Unidades: metros, m⁻¹.
#
# Coeficientes Rayleigh calculados con µ_R(h) = 0.0116·exp(-h/8.5) km⁻¹
# y promediados exponencialmente sobre cada capa:
#   µ̄ = µ₀·H/(z_top - z_bot) · [exp(-z_bot/H) - exp(-z_top/H)]

LAYERS = [
    {   # Capa 1: Capa límite (0–2 km) — Solo aerosoles (Mie)
        'name': 'Capa limite (0-2 km)',
        'z_bottom': 0.0,
        'z_top': 2000.0,
        'mu_ext': 0.30e-3,                          # 0.30 km⁻¹ en m⁻¹
        'mfp': 1.0 / 0.30e-3,                       # ~3333 m
        'scattering_type': 'mie',
        'ssa': 0.90,
        'mie_params': {
            'radius': 0.5e-6,                        # 0.5 µm (urbano)
            'wavelength': 550e-9,                    # 550 nm
            'm': 1.45 + 0.01j,                      # absorción moderada
        },
    },
    {   # Capa 2: Troposfera libre (2–6 km) — Mixto Rayleigh + Mie
        'name': 'Troposfera libre (2-6 km)',
        'z_bottom': 2000.0,
        'z_top': 6000.0,
        # µ_ext total = µ_s(Rayleigh) + µ_ext(Mie)
        # µ_s(Rayleigh) ≈ 0.009 km⁻¹ (escalado ~4 km altitud promedio)
        # µ_ext(Mie)    ≈ 0.030 km⁻¹ (aerosol continental libre)
        'mu_ext': (0.009 + 0.030) * 1e-3,           # 0.039 km⁻¹ en m⁻¹
        'mfp': 1.0 / ((0.009 + 0.030) * 1e-3),      # ~25641 m
        'scattering_type': 'mixed',
        'prob_rayleigh': 0.009 / (0.009 + 0.030),   # ~0.231
        'ssa_rayleigh': 1.0,
        'ssa_mie': 0.92,
        'mie_params': {
            'radius': 0.3e-6,                        # 0.3 µm (continental)
            'wavelength': 550e-9,
            'm': 1.45 + 0.005j,                     # absorción baja
        },
        'rayleigh_delta': 0.0279,
    },
    {   # Capa 3: Troposfera alta (6–12 km) — Solo Rayleigh
        'name': 'Troposfera alta (6-12 km)',
        'z_bottom': 6000.0,
        'z_top': 12000.0,
        # µ_s(Rayleigh) ≈ 0.004 km⁻¹ (densidad ~37% del nivel del mar)
        'mu_ext': 0.004e-3,                          # 0.004 km⁻¹ en m⁻¹
        'mfp': 1.0 / 0.004e-3,                      # 250000 m
        'scattering_type': 'rayleigh',
        'ssa': 1.0,
        'rayleigh_delta': 0.0279,
    },
    {   # Capa 4: Estratósfera (12–50 km) — Solo Rayleigh (molecular/aire)
        'name': 'Estratosfera (12-50 km)',
        'z_bottom': 12000.0,
        'z_top': 50000.0,
        # Promedio exponencial: µ̄ = 0.0116·8.5/38·[e^(-12/8.5) - e^(-50/8.5)]
        #                        ≈ 0.000626 km⁻¹
        'mu_ext': 0.000626e-3,                       # 6.26e-4 km⁻¹ en m⁻¹
        'mfp': 1.0 / 0.000626e-3,                   # ~1,597,444 m
        'scattering_type': 'rayleigh',
        'ssa': 1.0,
        'rayleigh_delta': 0.0279,
    },
    {   # Capa 5: Mesósfera (50–85 km) — Solo Rayleigh (molecular/aire)
        'name': 'Mesosfera (50-85 km)',
        'z_bottom': 50000.0,
        'z_top': 85000.0,
        # Promedio exponencial: µ̄ = 0.0116·8.5/35·[e^(-50/8.5) - e^(-85/8.5)]
        #                        ≈ 7.65e-6 km⁻¹  (casi transparente)
        'mu_ext': 7.65e-9,                           # 7.65e-6 km⁻¹ en m⁻¹
        'mfp': 1.0 / 7.65e-9,                       # ~130,718,954 m
        'scattering_type': 'rayleigh',
        'ssa': 1.0,
        'rayleigh_delta': 0.0279,
    },
]

# ─────────────────────────────────────────────────────────────────────
#  PARÁMETROS DE SIMULACIÓN
# ─────────────────────────────────────────────────────────────────────
Z_SOURCE       = 90000.0       # fuente a 90 km (sobre la mesopausa)
XY_LIMIT       = 50000.0       # dominio lateral ±50 km
X_SOURCE       = np.linspace(-5000.0, 5000.0, 5)
Y_SOURCE       = np.linspace(-5000.0, 5000.0, 5)
N_PHOTONS      = 200000
MAX_SCATTERS   = 500
SEED           = 0
NTHETA         = 2000


# ╔═══════════════════════════════════════════════════════════════════╗
# ║        PARTE 1: PRE-CÓMPUTO DE ÓPTICA POR CAPA                   ║
# ╚═══════════════════════════════════════════════════════════════════╝

def precompute_layer_optics(layers, Ntheta=2000):
    """
    Pre-calcula phase function, matriz de Mueller, CDF y sampler
    para cada capa. Las capas mixtas pre-computan ambos tipos.
    """
    for layer in layers:
        stype = layer['scattering_type']

        if stype == 'rayleigh':
            delta = layer['rayleigh_delta']
            print(f"  Pre-computando Rayleigh para: {layer['name']}  (delta={delta})")
            theta_g, P_g, pdf_g = rayleigh_phase_function(delta, Ntheta)
            mueller_g = rayleigh_phase_matrix(theta_g, delta)
            cdf_g, sampler = build_cdf(theta_g, pdf_g)
            layer['optics'] = {
                'theta_grid': theta_g, 'P_grid': P_g, 'pdf_grid': pdf_g,
                'cdf_grid': cdf_g, 'sample_theta': sampler,
                'mueller_grid': mueller_g,
            }

        elif stype == 'mie':
            p = layer['mie_params']
            print(f"  Pre-computando Mie para: {layer['name']}  "
                  f"(r={p['radius']*1e6:.1f} um, m={p['m']})")
            theta_g, P_g, pdf_g = mie_phase_function(
                p['radius'], p['wavelength'], p['m'], Ntheta=Ntheta)
            _, mueller_g = mie_mueller_matrix_grid(
                p['radius'], p['wavelength'], p['m'], Ntheta=Ntheta)
            cdf_g, sampler = build_cdf(theta_g, pdf_g)
            layer['optics'] = {
                'theta_grid': theta_g, 'P_grid': P_g, 'pdf_grid': pdf_g,
                'cdf_grid': cdf_g, 'sample_theta': sampler,
                'mueller_grid': mueller_g,
            }

        elif stype == 'mixed':
            # Rayleigh
            delta = layer['rayleigh_delta']
            print(f"  Pre-computando Rayleigh para: {layer['name']}  (delta={delta})")
            theta_r, P_r, pdf_r = rayleigh_phase_function(delta, Ntheta)
            mueller_r = rayleigh_phase_matrix(theta_r, delta)
            cdf_r, sampler_r = build_cdf(theta_r, pdf_r)

            layer['optics'] = {
                'rayleigh': {
                    'theta_grid': theta_r, 'P_grid': P_r, 'pdf_grid': pdf_r,
                    'cdf_grid': cdf_r, 'sample_theta': sampler_r,
                    'mueller_grid': mueller_r,
                },
            }

            # Mie: una o varias especies
            if 'mie_components' in layer:
                # Múltiples especies de aerosol
                mie_optics_list = []
                for comp in layer['mie_components']:
                    p = comp['mie_params']
                    cname = comp.get('name', 'Mie')
                    print(f"  Pre-computando {cname} para: {layer['name']}  "
                          f"(r={p['radius']*1e6:.2f} um, m={p['m']})")
                    theta_m, P_m, pdf_m = mie_phase_function(
                        p['radius'], p['wavelength'], p['m'], Ntheta=Ntheta)
                    _, mueller_m = mie_mueller_matrix_grid(
                        p['radius'], p['wavelength'], p['m'], Ntheta=Ntheta)
                    cdf_m, sampler_m = build_cdf(theta_m, pdf_m)
                    mie_optics_list.append({
                        'name': cname,
                        'theta_grid': theta_m, 'P_grid': P_m, 'pdf_grid': pdf_m,
                        'cdf_grid': cdf_m, 'sample_theta': sampler_m,
                        'mueller_grid': mueller_m,
                    })
                layer['optics']['mie_components'] = mie_optics_list
                # Para compatibilidad: 'mie' apunta al primer componente
                layer['optics']['mie'] = mie_optics_list[0]
            else:
                # Una sola especie Mie (compatibilidad con código existente)
                p = layer['mie_params']
                print(f"  Pre-computando Mie para: {layer['name']}  "
                      f"(r={p['radius']*1e6:.1f} um, m={p['m']})")
                theta_m, P_m, pdf_m = mie_phase_function(
                    p['radius'], p['wavelength'], p['m'], Ntheta=Ntheta)
                _, mueller_m = mie_mueller_matrix_grid(
                    p['radius'], p['wavelength'], p['m'], Ntheta=Ntheta)
                cdf_m, sampler_m = build_cdf(theta_m, pdf_m)
                layer['optics']['mie'] = {
                    'theta_grid': theta_m, 'P_grid': P_m, 'pdf_grid': pdf_m,
                    'cdf_grid': cdf_m, 'sample_theta': sampler_m,
                    'mueller_grid': mueller_m,
                }


# ╔═══════════════════════════════════════════════════════════════════╗
# ║          PARTE 2: HELPERS DE GEOMETRÍA                            ║
# ╚═══════════════════════════════════════════════════════════════════╝

def get_layer_index(z, layers):
    """
    Asigna un índice de capa a cada posición z.
    Retorna array de enteros (-1 si está fuera de todas las capas).
    """
    layer_idx = np.full(len(z), -1, dtype=int)
    for i, layer in enumerate(layers):
        mask = (z >= layer['z_bottom']) & (z < layer['z_top'])
        layer_idx[mask] = i
    # Borde superior de la última capa
    top = layers[-1]['z_top']
    layer_idx[np.abs(z - top) < 1e-6] = len(layers) - 1
    return layer_idx


def distance_to_boundary_vec(z, dz, z_bottom, z_top):
    """
    Distancia paramétrica t a lo largo del rayo para salir de la capa.
    Siempre positiva. Retorna inf si dz ≈ 0 (fotón horizontal).
    """
    t = np.full_like(z, np.inf, dtype=float)
    going_up   = dz > 1e-15
    going_down = dz < -1e-15
    t[going_up]   = (z_top    - z[going_up])   / dz[going_up]
    t[going_down] = (z_bottom - z[going_down]) / dz[going_down]
    # Proteger contra valores negativos por precisión numérica
    t = np.maximum(t, 0.0)
    return t


# ╔═══════════════════════════════════════════════════════════════════╗
# ║      PARTE 3: INTERACCIÓN (absorción + scattering)                ║
# ╚═══════════════════════════════════════════════════════════════════╝

def process_interaction(photon_idx, ssa, optics, rng,
                        stokes, direction, e_perp, e_par,
                        active, exit_type, stokes_out,
                        n_scatter_events, absorbed_layer, layer_index):
    """
    Aplica absorción/scattering para un grupo de fotones usando
    las propiedades ópticas dadas.

    Es el equivalente de las líneas 677–717 del código original.
    """
    if len(photon_idx) == 0:
        return

    n = len(photon_idx)

    # ── Absorción vs scattering ───────────────────────────────────
    U_abs = rng.uniform(0.0, 1.0, n)
    is_absorbed  = U_abs >= ssa
    is_scattered = ~is_absorbed

    # Fotones absorbidos
    if np.any(is_absorbed):
        abs_idx = photon_idx[is_absorbed]
        active[abs_idx]         = False
        exit_type[abs_idx]      = 'absorbed'
        stokes_out[abs_idx]     = 0.0
        absorbed_layer[abs_idx] = layer_index

    # Fotones dispersados
    if np.any(is_scattered):
        scat_idx = photon_idx[is_scattered]
        n_scat = len(scat_idx)

        theta_s = optics['sample_theta'](
            np.clip(rng.uniform(0.0, 1.0, n_scat), 1e-15, 1.0))
        phi_s = rng.uniform(0.0, 2*np.pi, n_scat)

        s_new, d_new, ep_new, epar_new = apply_mueller_scattering(
            stokes[scat_idx], direction[scat_idx],
            e_perp[scat_idx], e_par[scat_idx],
            theta_s, phi_s,
            optics['mueller_grid'], optics['theta_grid']
        )
        stokes[scat_idx]    = s_new
        direction[scat_idx] = d_new
        e_perp[scat_idx]    = ep_new
        e_par[scat_idx]     = epar_new
        n_scatter_events[scat_idx] += 1


# ╔═══════════════════════════════════════════════════════════════════╗
# ║       PARTE 4: SIMULACIÓN MONTE CARLO MULTICAPA                   ║
# ╚═══════════════════════════════════════════════════════════════════╝

def run_monte_carlo_multilayer(
    layers,
    z_source       = 15000.0,
    xy_limit       = 50000.0,
    x_source       = None,
    y_source       = None,
    n_photons      = 100000,
    max_scatters   = 500,
    seed           = 42,
    Ntheta         = 2000,
    solar_zenith_deg  = 0.0,
    solar_azimuth_deg = 0.0,
):
    """
    Simulación Monte Carlo polarizada multicapa.

    Los fotones entran desde z_source (arriba) viajando hacia abajo con un
    ángulo cenital solar (solar_zenith_deg) y azimutal (solar_azimuth_deg).
    Si solar_zenith_deg = 0, incidencia vertical (dz = -1).
    Atraviesan las capas definidas en 'layers' (ordenadas de abajo hacia arriba).

    Parámetros adicionales
    ----------------------
    solar_zenith_deg : float
        Ángulo cenital solar en grados (0 = vertical, 90 = rasante).
        Rango válido: [0, 89].
    solar_azimuth_deg : float
        Ángulo azimutal solar en grados (0 = hacia +x, 90 = hacia +y).

    Exit types:
      - 'Esp_adel':  fotón llega al suelo (z ≤ z_bottom de la capa más baja)
      - 'Esp_atras': fotón sale por arriba (z ≥ z_top de la capa más alta)
      - 'lateral':   escape por xy_limit
      - 'absorbed':  absorbido dentro de una capa
    """
    rng = np.random.default_rng(seed)

    z_domain_bottom = layers[0]['z_bottom']
    z_domain_top    = layers[-1]['z_top']

    # ── 1. Pre-computar óptica ─────────────────────────────────────
    print("Pre-computando propiedades ópticas por capa...")
    precompute_layer_optics(layers, Ntheta)

    # ── 2. Posiciones iniciales ────────────────────────────────────
    if x_source is None:
        x_source = np.linspace(-5000.0, 5000.0, 5)
    if y_source is None:
        y_source = np.linspace(-5000.0, 5000.0, 5)

    XX, YY = np.meshgrid(x_source, y_source)
    pos0_x = XX.ravel()
    pos0_y = YY.ravel()
    N_grid = len(pos0_x)

    if n_photons is None:
        n_photons = N_grid
    else:
        idx = np.arange(n_photons) % N_grid
        pos0_x = pos0_x[idx]
        pos0_y = pos0_y[idx]

    print(f"Simulando {n_photons} fotones (multicapa polarizado)...", flush=True)

    # ── 3. Inicializar arrays ──────────────────────────────────────
    pos = np.zeros((n_photons, 3))
    pos[:, 0] = pos0_x
    pos[:, 1] = pos0_y
    pos[:, 2] = z_source

    # ── 3b. Dirección inicial (ángulo cenital solar) ─────────────
    theta0 = np.radians(np.clip(solar_zenith_deg, 0.0, 89.0))
    phi0   = np.radians(solar_azimuth_deg)
    dx0 = np.sin(theta0) * np.cos(phi0)
    dy0 = np.sin(theta0) * np.sin(phi0)
    dz0 = -np.cos(theta0)   # siempre hacia abajo

    direction = np.zeros((n_photons, 3))
    direction[:, 0] = dx0
    direction[:, 1] = dy0
    direction[:, 2] = dz0

    stokes = np.zeros((n_photons, 4))
    stokes[:, 0] = 1.0       # luz no polarizada

    e_perp, e_par = init_polarization_basis(direction)

    paths     = [[pos[i].copy()] for i in range(n_photons)]
    active    = np.ones(n_photons, dtype=bool)
    exit_type = np.full(n_photons, 'active', dtype=object)
    stokes_out = np.zeros((n_photons, 4))
    n_scatter_events = np.zeros(n_photons, dtype=int)
    absorbed_layer   = np.full(n_photons, -1, dtype=int)
    scatter_count_by_layer = np.zeros(len(layers), dtype=int)

    # Estado de Stokes al cruzar el fondo de cada capa (yendo hacia abajo)
    n_layers = len(layers)
    stokes_at_layer_bottom = np.full((n_photons, n_layers, 4), np.nan)

    # ── 4. Espacio libre → tope del dominio ────────────────────────
    # Mover fotones de z_source a z_domain_top (con desplazamiento
    # horizontal si hay ángulo cenital ≠ 0)
    dz_free = z_source - z_domain_top  # distancia vertical recorrida
    if abs(dz0) > 1e-15:
        t_free = dz_free / abs(dz0)    # longitud de camino en espacio libre
    else:
        t_free = 0.0
    pos[:, 0] += dx0 * t_free
    pos[:, 1] += dy0 * t_free
    pos[:, 2] = z_domain_top
    for i in range(n_photons):
        paths[i].append(pos[i].copy())

    # ── 5. Loop principal de scattering multicapa ──────────────────
    for iteration in range(max_scatters):
        if not np.any(active):
            break

        idx_active = np.where(active)[0]
        z_act = pos[idx_active, 2]
        layer_idx = get_layer_index(z_act, layers)

        # Fotones fuera del dominio (no debería pasar, pero por seguridad)
        outside = layer_idx == -1
        if np.any(outside):
            out_idx = idx_active[outside]
            active[out_idx] = False
            stokes_out[out_idx] = stokes[out_idx]
            for gi in out_idx:
                z_f = pos[gi, 2]
                if z_f >= z_domain_top - 1e-6:
                    exit_type[gi] = 'Esp_atras'
                elif z_f <= z_domain_bottom + 1e-6:
                    exit_type[gi] = 'Esp_adel'
                else:
                    exit_type[gi] = 'lateral'

        # Procesar cada capa por separado
        for li in range(len(layers)):
            mask_layer = (layer_idx == li) & active[idx_active]
            if not np.any(mask_layer):
                continue

            photon_indices = idx_active[mask_layer]
            layer = layers[li]
            n_in_layer = len(photon_indices)

            # Samplear free path con el mfp de esta capa
            U_path = np.clip(rng.uniform(0.0, 1.0, n_in_layer), 1e-15, 1.0)
            free_path = -layer['mfp'] * np.log(U_path)

            # Distancia al borde de la capa
            dz = direction[photon_indices, 2]
            d_boundary = distance_to_boundary_vec(
                pos[photon_indices, 2], dz,
                layer['z_bottom'], layer['z_top']
            )

            # ── CASO A: cruza el borde de la capa ─────────────────
            crosses = free_path > d_boundary
            if np.any(crosses):
                cb_local = np.where(crosses)[0]
                cb_idx = photon_indices[cb_local]
                t_bnd = d_boundary[cb_local]

                # Mover al borde + empujar ligeramente para entrar
                # en la capa adyacente (evita quedar atrapado en el borde)
                NUDGE = 1e-6  # 1 micrómetro, despreciable vs km
                pos[cb_idx] += (t_bnd[:, np.newaxis] * direction[cb_idx]
                                + NUDGE * direction[cb_idx])

                # Registrar punto de path
                for gi in cb_idx:
                    paths[gi].append(pos[gi].copy())

                # Registrar Stokes al cruzar el fondo de la capa (hacia abajo)
                going_down = direction[cb_idx, 2] < 0
                if np.any(going_down):
                    down_idx = cb_idx[going_down]
                    stokes_at_layer_bottom[down_idx, li] = stokes[down_idx]

                # Verificar si sale del dominio completo
                z_new = pos[cb_idx, 2]
                exiting_top = z_new >= z_domain_top - 1e-6
                exiting_bot = z_new <= z_domain_bottom + 1e-6
                if xy_limit is not None:
                    exiting_lat = ((np.abs(pos[cb_idx, 0]) > xy_limit) |
                                   (np.abs(pos[cb_idx, 1]) > xy_limit))
                else:
                    exiting_lat = np.zeros(len(cb_idx), dtype=bool)

                exiting = exiting_top | exiting_bot | exiting_lat

                if np.any(exiting):
                    ex_idx = cb_idx[exiting]
                    active[ex_idx] = False
                    stokes_out[ex_idx] = stokes[ex_idx]
                    for gi in ex_idx:
                        z_f = pos[gi, 2]
                        if z_f >= z_domain_top - 1e-6:
                            exit_type[gi] = 'Esp_atras'
                        elif z_f <= z_domain_bottom + 1e-6:
                            exit_type[gi] = 'Esp_adel'
                        else:
                            exit_type[gi] = 'lateral'

                # Los que no salen del dominio quedan activos en la
                # interfaz — la propiedad sin memoria de la exponencial
                # permite re-samplear en la siguiente iteración con
                # el mfp de la nueva capa.

            # ── CASO B: interacción dentro de la capa ─────────────
            stays = ~crosses
            if np.any(stays):
                st_local = np.where(stays)[0]
                st_idx = photon_indices[st_local]
                fp_stay = free_path[st_local]

                # Mover al punto de interacción
                pos[st_idx] += fp_stay[:, np.newaxis] * direction[st_idx]
                for gi in st_idx:
                    paths[gi].append(pos[gi].copy())

                # Verificar escape lateral
                if xy_limit is not None:
                    lat_esc = ((np.abs(pos[st_idx, 0]) > xy_limit) |
                               (np.abs(pos[st_idx, 1]) > xy_limit))
                    if np.any(lat_esc):
                        lat_idx = st_idx[lat_esc]
                        active[lat_idx] = False
                        exit_type[lat_idx] = 'lateral'
                        stokes_out[lat_idx] = stokes[lat_idx]
                        # Filtrar los que quedan
                        still_ok = ~lat_esc
                        st_idx = st_idx[still_ok]

                if len(st_idx) == 0:
                    continue

                # Contar interacciones en esta capa
                scatter_count_by_layer[li] += len(st_idx)

                # Aplicar interacción según tipo de capa
                stype = layer['scattering_type']

                if stype == 'mixed':
                    # Decidir Rayleigh vs Mie para cada fotón
                    n_st = len(st_idx)
                    U_type = rng.uniform(0.0, 1.0, n_st)
                    is_rayleigh = U_type < layer['prob_rayleigh']
                    is_mie = ~is_rayleigh

                    # Rayleigh
                    if np.any(is_rayleigh):
                        process_interaction(
                            st_idx[is_rayleigh],
                            layer['ssa_rayleigh'],
                            layer['optics']['rayleigh'],
                            rng, stokes, direction, e_perp, e_par,
                            active, exit_type, stokes_out,
                            n_scatter_events, absorbed_layer, li
                        )

                    # Mie: una o múltiples especies
                    if np.any(is_mie):
                        mie_idx = st_idx[is_mie]
                        if 'mie_components' in layer:
                            # Múltiples especies: sortear cuál
                            comps = layer['mie_components']
                            optics_list = layer['optics']['mie_components']
                            fracs = np.array([c['fraction'] for c in comps])
                            fracs = fracs / fracs.sum()  # normalizar
                            cum_fracs = np.cumsum(fracs)
                            U_comp = rng.uniform(0.0, 1.0, len(mie_idx))
                            for ci, comp in enumerate(comps):
                                if ci == 0:
                                    mask_comp = U_comp < cum_fracs[0]
                                else:
                                    mask_comp = ((U_comp >= cum_fracs[ci-1]) &
                                                 (U_comp < cum_fracs[ci]))
                                if np.any(mask_comp):
                                    process_interaction(
                                        mie_idx[mask_comp],
                                        comp['ssa'],
                                        optics_list[ci],
                                        rng, stokes, direction, e_perp, e_par,
                                        active, exit_type, stokes_out,
                                        n_scatter_events, absorbed_layer, li
                                    )
                        else:
                            process_interaction(
                                mie_idx,
                                layer['ssa_mie'],
                                layer['optics']['mie'],
                                rng, stokes, direction, e_perp, e_par,
                                active, exit_type, stokes_out,
                                n_scatter_events, absorbed_layer, li
                            )

                elif stype == 'rayleigh':
                    process_interaction(
                        st_idx, layer['ssa'],
                        layer['optics'],
                        rng, stokes, direction, e_perp, e_par,
                        active, exit_type, stokes_out,
                        n_scatter_events, absorbed_layer, li
                    )

                elif stype == 'mie':
                    process_interaction(
                        st_idx, layer['ssa'],
                        layer['optics'],
                        rng, stokes, direction, e_perp, e_par,
                        active, exit_type, stokes_out,
                        n_scatter_events, absorbed_layer, li
                    )

        # Progreso cada 50 iteraciones
        if (iteration + 1) % 50 == 0:
            n_still = int(np.sum(active))
            print(f"  Iteración {iteration+1}/{max_scatters}: "
                  f"{n_still} fotones activos", flush=True)

    # ── 6. Estadísticas ───────────────────────────────────────────
    n_trans = int(np.sum(exit_type == 'Esp_adel'))
    n_refl  = int(np.sum(exit_type == 'Esp_atras'))
    n_lat   = int(np.sum(exit_type == 'lateral'))
    n_abs   = int(np.sum(exit_type == 'absorbed'))
    n_still = int(np.sum(exit_type == 'active'))

    stats = {
        "n_photons"                         : n_photons,
        "Esp_adel (salida frontal)"      : n_trans,
        "Esp_atras   "                      : n_refl,
        "lateral     (escape XY)"           : n_lat,
        "absorbed    (absorbidos)"          : n_abs,
        "activos_restantes"                 : n_still,
        "mean_scatters_per_photon"          : float(np.mean(n_scatter_events)),
    }

    # Absorbidos y scatterings por capa
    for i, layer in enumerate(layers):
        n_abs_layer = int(np.sum(absorbed_layer == i))
        stats[f"absorbed_in_{layer['name']}"] = n_abs_layer
        stats[f"scatter_in_{layer['name']}"] = int(scatter_count_by_layer[i])

    # Polarización para Esp. adelante
    if n_trans > 0:
        mask_t = exit_type == 'Esp_adel'
        S_t = stokes_out[mask_t]
        I_t, Q_t, U_t, V_t = S_t[:, 0], S_t[:, 1], S_t[:, 2], S_t[:, 3]
        safe_I = np.where(np.abs(I_t) > 1e-30, I_t, 1.0)
        dolp_t = np.sqrt(Q_t**2 + U_t**2) / safe_I
        stats["DoLP_mean_transmitted"] = float(np.mean(dolp_t))
        stats["Q/I_mean_transmitted"]  = float(np.mean(Q_t / safe_I))
        stats["U/I_mean_transmitted"]  = float(np.mean(U_t / safe_I))
        stats["V/I_mean_transmitted"]  = float(np.mean(V_t / safe_I))

    # Polarización para Esp. atrás
    if n_refl > 0:
        mask_r = exit_type == 'Esp_atras'
        S_r = stokes_out[mask_r]
        I_r, Q_r, U_r, V_r = S_r[:, 0], S_r[:, 1], S_r[:, 2], S_r[:, 3]
        safe_I = np.where(np.abs(I_r) > 1e-30, I_r, 1.0)
        dolp_r = np.sqrt(Q_r**2 + U_r**2) / safe_I
        stats["DoLP_mean_backscattered"] = float(np.mean(dolp_r))

    # Imprimir resumen
    print(f"\n  {'='*52}")
    print(f"  {'ESTADISTICAS DE SALIDA - CINCO CAPAS':^52}")
    print(f"  {'='*52}")
    print(f"  Transmitidos al suelo  (z=0)   : {n_trans:6d}  ({100*n_trans/n_photons:.1f}%)")
    print(f"  Retro-esparcidos arriba (z=85km): {n_refl:6d}  ({100*n_refl/n_photons:.1f}%)")
    print(f"  Escape lateral                  : {n_lat:6d}  ({100*n_lat/n_photons:.1f}%)")
    print(f"  Absorbidos                      : {n_abs:6d}  ({100*n_abs/n_photons:.1f}%)")
    if n_still > 0:
        print(f"  Activos restantes (max_scatters): {n_still:6d}  ({100*n_still/n_photons:.1f}%)")
    print(f"  Scatterings promedio por foton  : {stats['mean_scatters_per_photon']:.2f}")
    print(f"  {'-'*52}")
    print(f"  Interacciones por capa (scattering + absorcion):")
    for i, layer in enumerate(layers):
        ns = stats[f"scatter_in_{layer['name']}"]
        na = stats[f"absorbed_in_{layer['name']}"]
        tau = (layer['z_top'] - layer['z_bottom']) * layer['mu_ext']
        print(f"    {layer['name']:35s}: {ns:6d} interacc, "
              f"{na:5d} absorbidos  (tau={tau:.5f})")
    print(f"  {'='*52}")

    paths_np = [np.array(p) for p in paths]
    return (paths_np, exit_type, stats, layers, stokes_out,
            direction, n_scatter_events, absorbed_layer,
            stokes_at_layer_bottom)


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                    PARTE 5: PLOTS                                 ║
# ╚═══════════════════════════════════════════════════════════════════╝

def plot_3d_trajectories_multilayer(paths, exit_type, layers, z_source,
                                    xy_limit=None,
                                    max_paths_to_plot=300,
                                    title="Monte Carlo — Cinco Capas Atmosféricas",
                                    alpha=0.55, lw=0.8):
    """
    Trayectorias 3D con cajas coloreadas por capa.
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(14, 10))
    ax  = fig.add_subplot(111, projection='3d')

    paths_show = paths[:max_paths_to_plot] if max_paths_to_plot else paths
    exit_show  = exit_type[:max_paths_to_plot] if max_paths_to_plot else exit_type

    # Escala: siempre km para troposfera
    scale = 1e-3
    unit_lbl = "km"

    all_pts = np.vstack(paths_show) * scale
    xL, xH = all_pts[:, 0].min(), all_pts[:, 0].max()
    yL, yH = all_pts[:, 1].min(), all_pts[:, 1].max()
    mg = max(0.5, (xH - xL) * 0.06)
    xL -= mg;  xH += mg;  yL -= mg;  yH += mg

    # Forzar simetría centrada en (0,0)
    max_extent = max(abs(xL), abs(xH), abs(yL), abs(yH))
    xL, xH = -max_extent, max_extent
    yL, yH = -max_extent, max_extent

    # Colores por capa (5 capas)
    layer_colors = ['#FF9999', '#FFFF99', '#99CCFF', '#CC99FF', '#99FFCC']
    # rojo claro, amarillo, azul claro, violeta, verde menta
    layer_alphas = [0.12, 0.10, 0.08, 0.07, 0.06]

    def draw_box_region(zbot, ztop, color, face_alpha):
        XX, YY = np.meshgrid([xL, xH], [yL, yH])
        for zf in [zbot, ztop]:
            ax.plot_surface(XX, YY, np.full_like(XX, zf),
                            color=color, alpha=face_alpha)
        for xw in [xL, xH]:
            ZZ = np.array([[zbot, ztop], [zbot, ztop]])
            YW = np.array([[yL, yL], [yH, yH]])
            XW = np.full_like(ZZ, xw)
            ax.plot_surface(XW, YW, ZZ, color=color, alpha=face_alpha)
        for yw in [yL, yH]:
            ZZ = np.array([[zbot, ztop], [zbot, ztop]])
            XW = np.array([[xL, xL], [xH, xH]])
            YW = np.full_like(ZZ, yw)
            ax.plot_surface(XW, YW, ZZ, color=color, alpha=face_alpha)
        # Bordes
        corners_x = [xL, xH, xH, xL, xL]
        corners_y = [yL, yL, yH, yH, yL]
        for zf in [zbot, ztop]:
            ax.plot(corners_x, corners_y, [zf]*5,
                    color=color, linewidth=1.0, alpha=0.8)
        for xi, yi in [(xL, yL), (xH, yL), (xH, yH), (xL, yH)]:
            ax.plot([xi, xi], [yi, yi], [zbot, ztop],
                    color=color, linewidth=1.0, alpha=0.8)

    # Dibujar espacio libre (z_source → z_domain_top)
    z_top_domain = layers[-1]['z_top'] * scale
    z_src = z_source * scale
    draw_box_region(z_top_domain, z_src, color='lightsteelblue', face_alpha=0.06)

    # Dibujar las cinco capas
    for i, layer in enumerate(layers):
        zb = layer['z_bottom'] * scale
        zt = layer['z_top'] * scale
        draw_box_region(zb, zt, color=layer_colors[i], face_alpha=layer_alphas[i])

    # Trayectorias coloreadas por tipo de salida
    color_map = {
        'Esp_adel':  ('mediumseagreen', 'Transmitido (suelo)'),
        'Esp_atras': ('tomato',         'Retro-esparcido (espacio)'),
        'lateral':   ('darkorange',      'Escape lateral'),
        'absorbed':  ('black',           'Absorbido'),
    }
    plotted = set()
    for path, et in zip(paths_show, exit_show):
        if et not in color_map:
            continue
        col, lbl = color_map[et]
        p = path * scale
        ax.plot(p[:, 0], p[:, 1], p[:, 2],
                color=col, alpha=alpha, linewidth=lw,
                label=(lbl if lbl not in plotted else None))
        plotted.add(lbl)

    # Leyendas
    region_patches = [
        Patch(facecolor='lightsteelblue', alpha=0.4,
              label=f'Espacio libre [{z_top_domain:.0f}–{z_src:.0f}] {unit_lbl}'),
    ]
    for i, layer in enumerate(layers):
        zb = layer['z_bottom'] * scale
        zt = layer['z_top'] * scale
        region_patches.append(
            Patch(facecolor=layer_colors[i], alpha=0.5,
                  label=f"{layer['name']}")
        )

    exit_handles = []
    for key in ['Esp_adel', 'Esp_atras', 'lateral', 'absorbed']:
        if color_map[key][1] in plotted:
            col, lbl = color_map[key]
            exit_handles.append(Line2D([0], [0], color=col, linewidth=4.0, label=lbl))

    leg1 = ax.legend(handles=region_patches, loc='upper left',
                     fontsize=11, title='Capas', title_fontsize=13)
    ax.add_artist(leg1)
    ax.legend(handles=exit_handles, loc='upper right', fontsize=12,
              title='Tipo de salida', title_fontsize=14)

    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_zlabel(f"z ({unit_lbl})")
    ax.set_xlim(xL, xH)
    ax.set_ylim(yL, yH)
    ax.set_title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_trajectories_3D.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"Plot 3-D guardado en MC_trajectories_3D.png")


def plot_exit_statistics_multilayer(stats, n_photons):
    """Barras + pie de estadísticas de salida."""
    labels  = ['Transmitido\n(suelo)', 'Retro-esparcido\n(espacio)',
               'Lateral\n(escape XY)', 'Absorbido']
    keys    = ['Esp_adel (salida frontal)', 'Esp_atras   ',
               'lateral     (escape XY)', 'absorbed    (absorbidos)']
    colors  = ['mediumseagreen', 'tomato', 'darkorange', 'dimgray']
    valores = [stats.get(k, 0) for k in keys]
    porcs   = [100*v/n_photons for v in valores]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f"Estadísticas de salida — Cinco Capas — {n_photons} fotones",
                 fontweight='bold')

    bars = ax1.bar(labels, valores, color=colors, edgecolor='black',
                   linewidth=0.7, alpha=0.85)
    for bar, v, p in zip(bars, valores, porcs):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(max(valores), 1)*0.01,
                 f'{v}  ({p:.1f}%)', ha='center', va='bottom', fontsize=12)
    ax1.set_ylabel("Número de fotones")
    ax1.set_title("Conteo por tipo de salida")
    ax1.set_ylim(0, max(max(valores), 1)*1.25)
    ax1.grid(axis='y', alpha=0.3)

    nz = [(v, c, l) for v, c, l in zip(valores, colors, labels) if v > 0]
    if nz:
        vals_nz, cols_nz, labs_nz = zip(*nz)
        ax2.pie(vals_nz, labels=labs_nz, colors=cols_nz,
                autopct='%1.1f%%', startangle=90,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
                textprops={'fontsize': 12})
    ax2.set_title("Distribución porcentual")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_exit_statistics.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Estadísticas de salida guardadas en MC_exit_statistics.png")


def plot_absorption_by_layer(stats, layers, n_photons):
    """Gráfico de barras mostrando absorción por capa."""
    layer_names = [layer['name'] for layer in layers]
    abs_counts = [stats.get(f"absorbed_in_{name}", 0) for name in layer_names]

    if sum(abs_counts) == 0:
        print("  No hay fotones absorbidos — se omite gráfico por capa.")
        return

    layer_colors = ['#FF6666', '#FFD700', '#6699CC', '#9966CC', '#66CC99']

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(layer_names, abs_counts, color=layer_colors[:len(layers)],
                  edgecolor='black', linewidth=0.7, alpha=0.85)
    for bar, v in zip(bars, abs_counts):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(max(abs_counts), 1)*0.01,
                f'{v}  ({100*v/n_photons:.1f}%)',
                ha='center', va='bottom', fontsize=12)

    ax.set_ylabel("Fotones absorbidos")
    ax.set_title("Absorción por capa atmosférica", fontweight='bold')
    ax.set_ylim(0, max(max(abs_counts), 1)*1.3)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15, ha='right')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_absorption_by_layer.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Absorción por capa guardada en MC_absorption_by_layer.png")


def plot_intensity_profile_multilayer(paths, exit_type, layers,
                                      n_photons, n_bins=100):
    """
    Perfil de intensidad I(z)/I₀ vs altitud a través de las cinco capas.
    Compara con la atenuación teórica (Beer-Lambert por capa).
    """
    z_bottom = layers[0]['z_bottom']
    z_top    = layers[-1]['z_top']

    z_edges = np.linspace(z_bottom, z_top, n_bins + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    dz_bin = z_edges[1] - z_edges[0]
    counts = np.zeros(n_bins, dtype=float)

    for path in paths:
        pts = np.asarray(path)
        zz = pts[:, 2]
        for k in range(len(zz) - 1):
            z_lo = min(zz[k], zz[k + 1])
            z_hi = max(zz[k], zz[k + 1])
            if z_hi - z_lo < 1e-12:
                continue
            i_lo = np.searchsorted(z_edges, z_lo, side='right') - 1
            i_hi = np.searchsorted(z_edges, z_hi, side='left')
            i_lo = max(i_lo, 0)
            i_hi = min(i_hi, n_bins)
            for ib in range(i_lo, i_hi):
                bin_lo = max(z_lo, z_edges[ib])
                bin_hi = min(z_hi, z_edges[ib + 1])
                counts[ib] += (bin_hi - bin_lo) / dz_bin

    I_mc = counts / n_photons

    # Beer-Lambert teórica por capa (descendente: desde z_top)
    I_theory = np.zeros(n_bins)
    for i, z in enumerate(z_centers):
        # Profundidad óptica acumulada desde z_top hasta z
        tau = 0.0
        for layer in reversed(layers):
            if z >= layer['z_top']:
                # Ya pasó esta capa completamente
                tau += (layer['z_top'] - layer['z_bottom']) * layer['mu_ext']
            elif z >= layer['z_bottom']:
                # Parcialmente dentro de esta capa
                tau += (layer['z_top'] - z) * layer['mu_ext']
                break
            # Si z < z_bottom, esta capa está completamente arriba
        I_theory[i] = np.exp(-tau)

    # Gráfico
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Perfil de intensidad vs altitud — Cinco Capas",
                 fontweight='bold')

    layer_colors_bg = ['#FF999933', '#FFFF9933', '#99CCFF33', '#CC99FF33', '#99FFCC33']
    layer_colors_line = ['#FF6666', '#FFD700', '#6699CC', '#9966CC', '#66CC99']

    for ax, use_log in zip(axes, [False, True]):
        # Fondo coloreado por capa
        for i, layer in enumerate(layers):
            ax.axvspan(layer['z_bottom'] * 1e-3, layer['z_top'] * 1e-3,
                       alpha=0.15, color=layer_colors_line[i],
                       label=layer['name'] if not use_log else None)
        # Líneas de borde
        for layer in layers:
            ax.axvline(layer['z_bottom'] * 1e-3, color='gray',
                       linestyle=':', linewidth=0.8, alpha=0.5)
            ax.axvline(layer['z_top'] * 1e-3, color='gray',
                       linestyle=':', linewidth=0.8, alpha=0.5)

        ax.plot(z_centers * 1e-3, I_mc, 'o-', color='steelblue',
                markersize=2, lw=1.5, label='Monte Carlo')
        ax.plot(z_centers * 1e-3, I_theory, '--', color='crimson', lw=2,
                label=r'Beer-Lambert $e^{-\tau(z)}$')
        ax.set_xlabel("Altitud (km)")
        ax.set_ylabel("I(z) / I₀")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        if use_log:
            ax.set_yscale('log')
            ax.set_title("Escala logarítmica")
        else:
            ax.set_title("Escala lineal")

    plt.tight_layout()
    fname = "MC_intensity_profile.png"
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Perfil de intensidad guardado en {fname}")


def plot_exit_distribution_multilayer(paths, exit_type, layers,
                                      n_scatter_events=None,
                                      title_prefix="Distribución de salida — Cinco Capas"):
    """
    Distribución espacial XY de fotones transmitidos (z=0) y
    retro-esparcidos (z=85 km).
    """
    z_bottom = layers[0]['z_bottom']
    z_top    = layers[-1]['z_top']

    trans_mask = np.array([et == 'Esp_adel'  for et in exit_type])
    refl_mask  = np.array([et == 'Esp_atras' for et in exit_type])

    trans_pts = [p[-1, :2] for p, m in zip(paths, trans_mask) if m]
    refl_pts  = [p[-1, :2] for p, m in zip(paths, refl_mask)  if m]

    if n_scatter_events is not None:
        scat_mask = trans_mask & (n_scatter_events > 0)
        trans_scat_pts = [p[-1, :2] for p, m in zip(paths, scat_mask) if m]
    else:
        trans_scat_pts = []

    has_trans = len(trans_pts) > 0
    has_refl  = len(refl_pts) > 0
    has_scat  = len(trans_scat_pts) > 0
    n_cols = 3 if has_scat else 2

    if not has_trans and not has_refl:
        print("No hay fotones transmitidos ni retro-esparcidos.")
        return

    scale = 1e-3
    unit_lbl = "km"

    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 6))
    if n_cols == 2:
        axes = list(axes)
    fig.suptitle(title_prefix, fontweight='bold')

    # Panel 1: Retro-esparcidos (z = z_top)
    ax = axes[0]
    if has_refl:
        refl_arr = np.array(refl_pts) * scale
        h = ax.hexbin(refl_arr[:, 0], refl_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
    else:
        ax.text(0.5, 0.5, "Sin fotones retro-esparcidos",
                ha='center', va='center', transform=ax.transAxes)
    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_title(f"Retro-esparcidos — z = {z_top*scale:.0f} {unit_lbl}")
    ax.set_aspect('equal')

    # Panel 2: Transmitidos (z = z_bottom)
    ax = axes[1]
    if has_trans:
        trans_arr = np.array(trans_pts) * scale
        h = ax.hexbin(trans_arr[:, 0], trans_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
    else:
        ax.text(0.5, 0.5, "Sin fotones transmitidos",
                ha='center', va='center', transform=ax.transAxes)
    ax.set_xlabel(f"x ({unit_lbl})")
    ax.set_ylabel(f"y ({unit_lbl})")
    ax.set_title(f"Transmitidos al suelo — z = {z_bottom*scale:.0f} {unit_lbl}")
    ax.set_aspect('equal')

    # Panel 3: Transmitidos con scattering
    if has_scat:
        ax = axes[2]
        scat_arr = np.array(trans_scat_pts) * scale
        h = ax.hexbin(scat_arr[:, 0], scat_arr[:, 1],
                      gridsize=40, cmap='hot', mincnt=1)
        plt.colorbar(h, ax=ax, label="Nº fotones")
        ax.set_xlabel(f"x ({unit_lbl})")
        ax.set_ylabel(f"y ({unit_lbl})")
        n_direct = len(trans_pts) - len(trans_scat_pts)
        ax.set_title(f"Transmitidos (sin directos, excl. {n_direct})\n"
                     f"z = {z_bottom*scale:.0f} {unit_lbl}")
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_exit_distribution.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"Distribución de salida guardada en MC_exit_distribution.png")


def plot_polarization_maps_multilayer(paths, exit_type, stokes_out, layers,
                                      n_scatter_events=None,
                                      model_label="Cinco Capas"):
    """
    Mapas de DoLP y AoLP para fotones transmitidos y retro-esparcidos.
    """
    z_bottom = layers[0]['z_bottom']
    z_top    = layers[-1]['z_top']

    cases = [
        ("Retro-esparcido (espacio)", "Esp_atras", z_top),
    ]
    if n_scatter_events is not None:
        cases.append(("Transmitido (sin directos)", "Esp_adel_scat", z_bottom))

    for exit_label, exit_key, z_plane in cases:
        if exit_key == "Esp_adel_scat":
            mask = (exit_type == 'Esp_adel') & (n_scatter_events > 0)
            fname_key = "transmitted_scat"
        else:
            mask = exit_type == exit_key
            fname_key = "backscattered"
        n_exit = int(np.sum(mask))
        if n_exit < 10:
            print(f"  Pocos fotones {exit_label.lower()} ({n_exit}) — se omite mapa.")
            continue

        S = stokes_out[mask]
        I, Q, U, V = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
        safe_I = np.where(np.abs(I) > 1e-30, I, 1.0)
        dolp = np.sqrt(Q**2 + U**2) / safe_I
        aolp = 0.5 * np.arctan2(U, Q) * 180.0 / np.pi

        exit_pts = np.array([p[-1, :2] for p, m in zip(paths, mask) if m])
        pts = exit_pts * 1e-3  # km

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Polarización — {exit_label} — {model_label}\n"
            f"z = {z_plane*1e-3:.0f} km  ({n_exit} fotones)",
            fontweight='bold'
        )

        # DoLP: usar percentil 95 como vmax para excluir atípicos
        dolp_p95 = np.percentile(dolp, 95)
        dolp_vmax = max(dolp_p95, 0.01)  # mínimo 0.01 para evitar rango nulo
        sc1 = ax1.scatter(pts[:, 0], pts[:, 1], c=dolp, cmap='inferno',
                          s=2, vmin=0, vmax=dolp_vmax, alpha=0.7)
        plt.colorbar(sc1, ax=ax1, label="DoLP")
        ax1.set_xlabel("x (km)");  ax1.set_ylabel("y (km)")
        ax1.set_title(f"DoLP = √(Q² + U²) / I   (vmax={dolp_vmax:.4f}, p95)")
        ax1.set_aspect('equal')

        # AoLP: centrar en 0, usar percentiles 2.5–97.5
        aolp_lo = np.percentile(aolp, 2.5)
        aolp_hi = np.percentile(aolp, 97.5)
        aolp_ext = max(abs(aolp_lo), abs(aolp_hi), 1.0)
        sc2 = ax2.scatter(pts[:, 0], pts[:, 1], c=aolp, cmap='RdBu_r',
                          s=2, vmin=-aolp_ext, vmax=aolp_ext, alpha=0.7)
        plt.colorbar(sc2, ax=ax2, label="AoLP (°)")
        ax2.set_xlabel("x (km)");  ax2.set_ylabel("y (km)")
        ax2.set_title(f"AoLP = ½·atan2(U, Q)   (rango ±{aolp_ext:.1f}°)")
        ax2.set_aspect('equal')

        plt.tight_layout()
        fname = f"MC_polarization_{fname_key}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f"  Mapa de polarización ({exit_label}) guardado en {fname}")


def plot_stokes_histograms_multilayer(exit_type, stokes_out,
                                      n_scatter_events=None,
                                      model_label="Cinco Capas"):
    """Histogramas de Stokes normalizados para fotones transmitidos (sin directos)."""
    cases = []
    if n_scatter_events is not None:
        cases.append((
            "Transmitido (sin directos)",
            (exit_type == 'Esp_adel') & (n_scatter_events > 0),
            "MC_stokes_histograms_scat.png",
        ))

    for case_label, mask, fname in cases:
        n_t = int(np.sum(mask))
        if n_t < 10:
            print(f"  Pocos fotones {case_label.lower()} ({n_t}) — se omite histograma.")
            continue

        S = stokes_out[mask]
        I = S[:, 0]
        safe_I = np.where(np.abs(I) > 1e-30, I, 1.0)
        QI = S[:, 1] / safe_I
        UI = S[:, 2] / safe_I
        VI = S[:, 3] / safe_I
        dolp = np.sqrt(QI**2 + UI**2)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"Distribución de Stokes — {case_label} — {model_label}\n"
            f"({n_t} fotones)", fontweight='bold'
        )

        for ax, data, label, color in [
            (axes[0, 0], QI,   "Q / I", "steelblue"),
            (axes[0, 1], UI,   "U / I", "darkorange"),
            (axes[1, 0], VI,   "V / I", "seagreen"),
            (axes[1, 1], dolp, "DoLP",  "crimson"),
        ]:
            ax.hist(data, bins=80, color=color, alpha=0.7,
                    edgecolor='black', linewidth=0.3)
            ax.axvline(np.mean(data), color='black', lw=1.5, ls='--',
                       label=f"media = {np.mean(data):.4f}")
            ax.set_xlabel(label)
            ax.set_ylabel("Conteo")
            ax.set_title(label)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f"  Histogramas de Stokes ({case_label}) guardados en {fname}")


def plot_exit_angles_multilayer(exit_type, direction,
                                n_scatter_events=None,
                                model_label="Cinco Capas"):
    """Histogramas del ángulo polar de salida."""
    mask_trans = exit_type == 'Esp_adel'
    mask_back  = exit_type == 'Esp_atras'
    mask_trans_scat = (mask_trans & (n_scatter_events > 0)
                       if n_scatter_events is not None else None)
    n_trans = int(np.sum(mask_trans))
    n_back  = int(np.sum(mask_back))
    n_trans_scat = int(np.sum(mask_trans_scat)) if mask_trans_scat is not None else 0

    if n_trans < 5 and n_back < 5:
        print("  Pocos fotones — se omite gráfico de ángulos de salida.")
        return

    n_cols = 3 if (mask_trans_scat is not None and n_trans_scat >= 5) else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 6))
    fig.suptitle(f"Ángulo de salida respecto a la normal — {model_label}",
                 fontweight='bold')

    def _hist_angle(ax, mask, n, title, color):
        if n >= 5:
            dz = direction[mask, 2]
            theta = np.degrees(np.arccos(np.clip(np.abs(dz), 0, 1)))
            ax.hist(theta, bins=60, color=color, alpha=0.75,
                    edgecolor='black', linewidth=0.3)
            ax.axvline(np.mean(theta), color='black', lw=1.5, ls='--',
                       label=f"media = {np.mean(theta):.1f}°")
            ax.legend()
        else:
            ax.text(0.5, 0.5, f"Sin fotones ({n})",
                    ha='center', va='center', transform=ax.transAxes)
        ax.set_xlabel("Ángulo θ (°)")
        ax.set_ylabel("Número de fotones")
        ax.set_title(f"{title}\n({n} fotones)")
        ax.set_xlim(0, 90)
        ax.grid(True, alpha=0.3)

    _hist_angle(axes[0], mask_back, n_back,
                "Retro-esparcido — z = 85 km", 'tomato')
    _hist_angle(axes[1], mask_trans, n_trans,
                "Transmitido — z = 0 km", 'mediumseagreen')
    if n_cols == 3:
        _hist_angle(axes[2], mask_trans_scat, n_trans_scat,
                    "Transmitido (sin directos)", 'teal')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_exit_angles.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print("  Ángulos de salida guardados en MC_exit_angles.png")


def plot_phase_functions(layers):
    """Muestra la phase function en coordenadas polares, agrupando capas Rayleigh."""
    # Agrupar capas por tipo de phase function (evitar redundancia)
    groups = []  # (titulo, [(label, theta, pdf, color), ...])

    rayleigh_names = []
    for layer in layers:
        stype = layer['scattering_type']
        if stype == 'rayleigh':
            rayleigh_names.append(layer['name'])
        elif stype == 'mie':
            groups.append((
                layer['name'],
                [('Mie', layer['optics']['theta_grid'],
                  layer['optics']['P_grid'], 'darkorange')],
            ))
        elif stype == 'mixed':
            opt_r = layer['optics']['rayleigh']
            plot_list = [
                (f"Rayleigh ({layer['prob_rayleigh']*100:.0f}%)",
                 opt_r['theta_grid'], opt_r['P_grid'], 'steelblue'),
            ]
            if 'mie_components' in layer['optics']:
                comp_colors = ['darkorange', 'saddlebrown', 'dimgray',
                               'darkviolet', 'teal']
                for ci, comp_opt in enumerate(layer['optics']['mie_components']):
                    cname = comp_opt['name']
                    plot_list.append((
                        cname,
                        comp_opt['theta_grid'], comp_opt['P_grid'],
                        comp_colors[ci % len(comp_colors)],
                    ))
            else:
                opt_m = layer['optics']['mie']
                plot_list.append((
                    f"Mie ({(1-layer['prob_rayleigh'])*100:.0f}%)",
                    opt_m['theta_grid'], opt_m['P_grid'], 'darkorange',
                ))
            groups.append((layer['name'], plot_list))

    # Agrupar todas las capas Rayleigh puras en un solo panel
    if rayleigh_names:
        for layer in layers:
            if layer['scattering_type'] == 'rayleigh':
                opt = layer['optics']
                break
        title_ray = "Rayleigh puro\n(" + ", ".join(rayleigh_names) + ")"
        groups.append((
            title_ray,
            [('Rayleigh', opt['theta_grid'], opt['P_grid'], 'steelblue')],
        ))

    n_panels = len(groups)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 7),
                             subplot_kw={'projection': 'polar'})
    if n_panels == 1:
        axes = [axes]
    fig.suptitle("Funciones de fase por capa atmosferica (coordenadas polares)",
                 fontweight='bold', y=1.02)

    for ax, (title, plots) in zip(axes, groups):
        has_non_rayleigh = len(plots) > 1 or 'Rayleigh' not in plots[0][0]
        for label, theta, pdf, color in plots:
            # Espejo: crear 360° reflejando [0,π] → [π,2π]
            theta_full = np.concatenate([theta, 2*np.pi - theta[::-1]])
            pdf_full = np.concatenate([pdf, pdf[::-1]])
            ax.plot(theta_full, pdf_full, color=color, lw=1.5, label=label)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        if has_non_rayleigh:
            ax.set_rscale('log')
        ax.set_title(title, fontsize=11, pad=15)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "MC_phase_functions_polar.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print("Funciones de fase (polar) guardadas en MC_phase_functions_polar.png")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║   PARTE 6: CONOS P90 — TRANSMITIDOS Y RETROESPARCIDOS             ║
# ╚═══════════════════════════════════════════════════════════════════╝

CONE_PCT = 90

def _collect_points_by_direction(paths, exit_type, layers, direction_key,
                                 max_sample=3000, seed=999):
    """
    Recopila puntos (x,y,z) de trayectorias que terminan con un tipo
    de salida dado ('Esp_adel' o 'Esp_atras'), dentro de cada capa.

    Retorna dict: layer_index -> (xs_km, ys_km, zs_km) o None.
    """
    rng = np.random.default_rng(seed)
    mask = np.array([et == direction_key for et in exit_type])
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return {li: None for li in range(len(layers))}

    sel = rng.choice(indices, size=min(max_sample, len(indices)), replace=False)

    result = {}
    for li, layer in enumerate(layers):
        z_bot = layer['z_bottom']
        z_top = layer['z_top']
        xs, ys, zs = [], [], []
        for pi in sel:
            pts = np.asarray(paths[pi])
            m = (pts[:, 2] >= z_bot) & (pts[:, 2] <= z_top)
            if np.any(m):
                xs.append(pts[m, 0] * 1e-3)
                ys.append(pts[m, 1] * 1e-3)
                zs.append(pts[m, 2] * 1e-3)
        if xs:
            result[li] = (np.concatenate(xs), np.concatenate(ys),
                          np.concatenate(zs))
        else:
            result[li] = None
    return result


def _compute_cone(xs, ys, zs, z_bot_km, z_top_km, n_slices=20):
    """
    Calcula el cono P{CONE_PCT} (radio que contiene el CONE_PCT% de los
    haces respecto al centroide) en rebanadas de altitud.
    """
    z_edges = np.linspace(z_bot_km, z_top_km, n_slices + 1)
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])

    r_pct = np.full(len(z_mids), np.nan)
    cx = np.full(len(z_mids), np.nan)
    cy = np.full(len(z_mids), np.nan)

    for i in range(len(z_mids)):
        mask = (zs >= z_edges[i]) & (zs < z_edges[i + 1])
        if np.sum(mask) < 10:
            continue
        xm, ym = xs[mask], ys[mask]
        cx[i] = np.median(xm)
        cy[i] = np.median(ym)
        r = np.sqrt((xm - cx[i])**2 + (ym - cy[i])**2)
        r_pct[i] = np.percentile(r, CONE_PCT)

    return z_mids, r_pct, cx, cy


def plot_cones_3d_and_projections(paths, exit_type, layers,
                                   direction_key='Esp_adel',
                                   label_prefix='Transmitidos',
                                   fname_prefix='cone_transmitted',
                                   max_sample=3000):
    """
    Genera graficas del cono P90 para haces transmitidos o retroesparcidos:
      1. Vista 3D con el cono P90 por capa (colores intensos).
      2. Vista en plano YZ (x=0).
      3. Vista en plano XZ (y=0).
    """
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    layer_colors = ['#CC2222', '#CC8800', '#2266BB', '#6622BB', '#22AA66']
    layer_labels = [layer['name'] for layer in layers]
    n_layers = len(layers)

    # Recopilar puntos por capa
    pts_by_layer = _collect_points_by_direction(
        paths, exit_type, layers, direction_key,
        max_sample=max_sample, seed=42)

    # Calcular conos por capa
    cone_data = []
    for li, layer in enumerate(layers):
        data = pts_by_layer[li]
        if data is None:
            cone_data.append(None)
            continue
        xs, ys, zs = data
        z_bot_km = layer['z_bottom'] * 1e-3
        z_top_km = layer['z_top'] * 1e-3
        n_slices = max(10, int((z_top_km - z_bot_km) / 0.5))
        n_slices = min(n_slices, 50)
        cone_data.append(_compute_cone(xs, ys, zs, z_bot_km, z_top_km,
                                        n_slices=n_slices))

    # Verificar que hay al menos un cono valido
    any_valid = any(cd is not None and np.any(np.isfinite(cd[1]))
                    for cd in cone_data)
    if not any_valid:
        print(f"  No hay datos suficientes para conos ({label_prefix}) — omitido.")
        return

    # ═══════════════════════════════════════════════════════════════════
    #  FIGURA 1: Vista 3D del cono P90
    # ═══════════════════════════════════════════════════════════════════
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    n_phi = 36
    phi_arr = np.linspace(0, 2 * np.pi, n_phi + 1)

    for li, layer in enumerate(layers):
        cd = cone_data[li]
        if cd is None:
            continue
        z_mids, r_pct, cx_c, cy_c = cd
        valid = np.isfinite(r_pct) & np.isfinite(cx_c) & np.isfinite(cy_c)
        if np.sum(valid) < 3:
            continue

        zv = z_mids[valid]
        rv = r_pct[valid]
        cxv = cx_c[valid]
        cyv = cy_c[valid]
        col = layer_colors[li % len(layer_colors)]

        # Superficie de revolucion
        nz = len(zv)
        for i in range(nz - 1):
            theta = phi_arr
            z_ring = np.array([zv[i], zv[i + 1]])
            r_ring = np.array([rv[i], rv[i + 1]])
            cx_ring = np.array([cxv[i], cxv[i + 1]])
            cy_ring = np.array([cyv[i], cyv[i + 1]])

            X = np.zeros((2, len(theta)))
            Y = np.zeros((2, len(theta)))
            Z = np.zeros((2, len(theta)))
            for k in range(2):
                X[k, :] = cx_ring[k] + r_ring[k] * np.cos(theta)
                Y[k, :] = cy_ring[k] + r_ring[k] * np.sin(theta)
                Z[k, :] = z_ring[k]

            ax.plot_surface(X, Y, Z, color=col, alpha=0.45,
                            linewidth=0, antialiased=True)

        # Linea del perfil
        ax.plot(cxv + rv, cyv, zv, color=col, lw=2.5, alpha=0.9)
        ax.plot(cxv - rv, cyv, zv, color=col, lw=2.5, alpha=0.9)
        ax.plot(cxv, cyv + rv, zv, color=col, lw=2.5, alpha=0.9)
        ax.plot(cxv, cyv - rv, zv, color=col, lw=2.5, alpha=0.9)

    # Fronteras de capa (lineas horizontales)
    x_range = 5.0
    for layer in layers:
        z_km = layer['z_bottom'] * 1e-3
        ax.plot([-x_range, x_range], [0, 0], [z_km, z_km],
                'k:', lw=0.7, alpha=0.4)
    z_top_km = layers[-1]['z_top'] * 1e-3
    ax.plot([-x_range, x_range], [0, 0], [z_top_km, z_top_km],
            'k:', lw=0.7, alpha=0.4)

    # Leyenda
    handles = [Patch(facecolor=layer_colors[i], alpha=0.6,
                     label=layer_labels[i])
               for i in range(n_layers) if cone_data[i] is not None]
    ax.legend(handles=handles, loc='upper left', fontsize=10,
              title=f'Cono P{CONE_PCT}', title_fontsize=12)

    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title(f"Cono P{CONE_PCT} — {label_prefix}\n"
                 f"Radio que contiene {CONE_PCT}% de trayectorias",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{fname_prefix}_3D.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Cono P{CONE_PCT} 3D ({label_prefix}) guardado en {fname_prefix}_3D.png")

    # ═══════════════════════════════════════════════════════════════════
    #  FIGURA 2: Vistas en plano YZ y XZ
    # ═══════════════════════════════════════════════════════════════════
    fig, (ax_yz, ax_xz) = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(f"Cono P{CONE_PCT} — {label_prefix} — Vistas en plano\n"
                 f"Radio que contiene {CONE_PCT}% de trayectorias",
                 fontweight='bold', fontsize=14)

    for li, layer in enumerate(layers):
        cd = cone_data[li]
        if cd is None:
            continue
        z_mids, r_pct, cx_c, cy_c = cd
        valid = np.isfinite(r_pct)
        if np.sum(valid) < 2:
            continue

        zv = z_mids[valid]
        rv = r_pct[valid]
        cxv = cx_c[valid] if np.any(np.isfinite(cx_c[valid])) else np.zeros_like(zv)
        cyv = cy_c[valid] if np.any(np.isfinite(cy_c[valid])) else np.zeros_like(zv)
        col = layer_colors[li % len(layer_colors)]

        # Vista YZ (corte en x=centroide)
        ax_yz.fill_betweenx(zv, cyv - rv, cyv + rv,
                             color=col, alpha=0.35)
        ax_yz.plot(cyv + rv, zv, '-', color=col, lw=2.5)
        ax_yz.plot(cyv - rv, zv, '-', color=col, lw=2.5)

        # Vista XZ (corte en y=centroide)
        ax_xz.fill_betweenx(zv, cxv - rv, cxv + rv,
                             color=col, alpha=0.35)
        ax_xz.plot(cxv + rv, zv, '-', color=col, lw=2.5)
        ax_xz.plot(cxv - rv, zv, '-', color=col, lw=2.5)

    # Fronteras de capa
    for ax in [ax_yz, ax_xz]:
        for layer in layers:
            z_km = layer['z_bottom'] * 1e-3
            ax.axhline(z_km, color='gray', lw=0.7, ls=':', alpha=0.5)
        ax.axhline(layers[-1]['z_top'] * 1e-3, color='gray',
                   lw=0.7, ls=':', alpha=0.5)
        ax.grid(True, alpha=0.3)

    ax_yz.set_xlabel("y (km)", fontsize=13)
    ax_yz.set_ylabel("Altitud z (km)", fontsize=13)
    ax_yz.set_title("Vista plano YZ", fontsize=13, fontweight='bold')

    ax_xz.set_xlabel("x (km)", fontsize=13)
    ax_xz.set_ylabel("Altitud z (km)", fontsize=13)
    ax_xz.set_title("Vista plano XZ", fontsize=13, fontweight='bold')

    # Leyenda compartida
    handles = [Patch(facecolor=layer_colors[i], alpha=0.5,
                     label=layer_labels[i])
               for i in range(n_layers) if cone_data[i] is not None]
    fig.legend(handles=handles, loc='lower center', ncol=min(n_layers, 5),
               fontsize=10, title=f'Cono P{CONE_PCT}', title_fontsize=12,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.06, 1, 0.92])
    plt.savefig(os.path.join(OUTPUT_DIR, f"{fname_prefix}_YZ_XZ.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Vistas YZ/XZ ({label_prefix}) guardadas en {fname_prefix}_YZ_XZ.png")

    # ═══════════════════════════════════════════════════════════════════
    #  FIGURA 3: Perfil radial del cono por capa (paneles individuales)
    # ═══════════════════════════════════════════════════════════════════
    n_valid = sum(1 for cd in cone_data if cd is not None)
    if n_valid == 0:
        return

    fig_prof, axes_prof = plt.subplots(1, n_layers, figsize=(5 * n_layers, 6))
    if n_layers == 1:
        axes_prof = [axes_prof]
    fig_prof.suptitle(
        f"Perfil del cono P{CONE_PCT} por capa — {label_prefix}\n"
        f"Radio que contiene el {CONE_PCT}% de las trayectorias",
        fontweight='bold', fontsize=14)

    for li, layer in enumerate(layers):
        ax = axes_prof[li]
        cd = cone_data[li]
        col = layer_colors[li % len(layer_colors)]

        if cd is None:
            ax.text(0.5, 0.5, "Sin datos", ha='center', va='center',
                    transform=ax.transAxes, fontsize=12)
            ax.set_title(layer['name'], fontsize=11, fontweight='bold')
            continue

        z_mids, r_pct, cx_c, cy_c = cd
        valid = np.isfinite(r_pct)

        ax.fill_betweenx(z_mids[valid], -r_pct[valid], r_pct[valid],
                         color=col, alpha=0.4, label=f'Cono P{CONE_PCT}')
        ax.plot(r_pct[valid], z_mids[valid], '-', color=col, lw=2.5)
        ax.plot(-r_pct[valid], z_mids[valid], '-', color=col, lw=2.5)
        ax.axvline(0, color='gray', lw=0.5, ls=':')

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
    plt.savefig(os.path.join(OUTPUT_DIR, f"{fname_prefix}_profile.png"),
                dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Perfil del cono ({label_prefix}) guardado en {fname_prefix}_profile.png")


# ╔═══════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                    ║
# ╚═══════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":

    import copy
    layers = copy.deepcopy(LAYERS)

    print("=" * 60)
    print(f"  {'SIMULACION MONTE CARLO - CINCO CAPAS ATMOSFERICAS':^56}")
    print("=" * 60)
    print(f"  Fuente              : z = {Z_SOURCE/1000:.0f} km (descendente)")
    print(f"  Dominio lateral     : +/-{XY_LIMIT/1000:.0f} km")
    print(f"  N fotones           : {N_PHOTONS}")
    print(f"  Max scatterings     : {MAX_SCATTERS}")
    print()
    for i, layer in enumerate(layers):
        print(f"  -- Capa {i+1}: {layer['name']} --")
        print(f"     Tipo scattering  : {layer['scattering_type']}")
        print(f"     mu_ext           : {layer['mu_ext']*1e3:.4f} km^-1")
        print(f"     mfp              : {layer['mfp']/1000:.1f} km")
        thickness = layer['z_top'] - layer['z_bottom']
        tau = thickness * layer['mu_ext']
        print(f"     Espesor          : {thickness/1000:.0f} km")
        print(f"     tau (prof. opt.) : {tau:.4f}")
        if layer['scattering_type'] == 'mie':
            print(f"     SSA              : {layer['ssa']:.2f}")
        elif layer['scattering_type'] == 'mixed':
            print(f"     SSA (Rayleigh)   : {layer['ssa_rayleigh']:.2f}")
            print(f"     SSA (Mie)        : {layer['ssa_mie']:.2f}")
            print(f"     P(Rayleigh)      : {layer['prob_rayleigh']:.3f}")
        else:
            print(f"     SSA              : {layer['ssa']:.2f}")
        print()
    print("=" * 60)

    # ── Ejecutar simulación ────────────────────────────────────────
    results = run_monte_carlo_multilayer(
        layers       = layers,
        z_source     = Z_SOURCE,
        xy_limit     = XY_LIMIT,
        x_source     = X_SOURCE,
        y_source     = Y_SOURCE,
        n_photons    = N_PHOTONS,
        max_scatters = MAX_SCATTERS,
        seed         = SEED,
        Ntheta       = NTHETA,
    )
    (paths, exit_type, stats, layers_out, stokes_out,
     direction_out, n_scat, absorbed_layer,
     stokes_at_layer_bottom) = results

    # ── Estadísticas completas ─────────────────────────────────────
    print("\n=== Estadísticas completas ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # ── Plots ──────────────────────────────────────────────────────

    # 1. Funciones de fase por capa
    plot_phase_functions(layers_out)

    # 2. Trayectorias 3D
    plot_3d_trajectories_multilayer(
        paths, exit_type, layers_out, Z_SOURCE,
        xy_limit=XY_LIMIT,
        max_paths_to_plot=300,
        alpha=0.5, lw=0.7,
    )

    # 3. Estadísticas de salida
    plot_exit_statistics_multilayer(stats, N_PHOTONS)

    # 4. Absorción por capa
    plot_absorption_by_layer(stats, layers_out, N_PHOTONS)

    # 5. Distribución espacial de salida
    plot_exit_distribution_multilayer(
        paths, exit_type, layers_out,
        n_scatter_events=n_scat,
    )

    # 6. Perfil de intensidad vs altitud
    plot_intensity_profile_multilayer(
        paths, exit_type, layers_out, N_PHOTONS,
    )

    # 7. Mapas de polarización
    plot_polarization_maps_multilayer(
        paths, exit_type, stokes_out, layers_out,
        n_scatter_events=n_scat,
    )

    # 8. Histogramas de Stokes
    plot_stokes_histograms_multilayer(
        exit_type, stokes_out, n_scatter_events=n_scat,
    )

    # 9. Ángulos de salida
    plot_exit_angles_multilayer(
        exit_type, direction_out, n_scatter_events=n_scat,
    )

    # 10. Conos P90 — Transmitidos (esparcimiento adelante)
    plot_cones_3d_and_projections(
        paths, exit_type, layers_out,
        direction_key='Esp_adel',
        label_prefix='Transmitidos (suelo)',
        fname_prefix='cone_transmitted',
    )

    # 11. Conos P90 — Retroesparcidos
    plot_cones_3d_and_projections(
        paths, exit_type, layers_out,
        direction_key='Esp_atras',
        label_prefix='Retroesparcidos (espacio)',
        fname_prefix='cone_backscattered',
    )

    print(f"\nTodos los resultados guardados en: {OUTPUT_DIR}")
