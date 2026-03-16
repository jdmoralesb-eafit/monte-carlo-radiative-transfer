import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# ─────────────────────────────────────────────────────────────────────
#  CONFIGURACIÓN GLOBAL — fuente tamaño 24
# ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size"        : 24,
    "axes.titlesize"   : 26,
    "axes.labelsize"   : 24,
    "xtick.labelsize"  : 22,
    "ytick.labelsize"  : 22,
    "legend.fontsize"  : 20,
    "figure.titlesize" : 28,
    "lines.linewidth"  : 2.5,
})

# ─────────────────────────────────────────────────────────────────────
#  CARPETA DE SALIDA
# ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "Rayleigh_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Carpeta de salida: {OUTPUT_DIR}\n")

def _save(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  Guardado: {name}")


# ─────────────────────────────────────────────────────────────────────
#  GASES
# ─────────────────────────────────────────────────────────────────────
GASES = {
    "N2":     {"label": "N₂",      "delta": 0.0210, "color": "#3A86FF", "ls": "-"},
    "O2":     {"label": "O₂",      "delta": 0.0580, "color": "#FF006E", "ls": "--"},
    "CO2":    {"label": "CO₂",     "delta": 0.0780, "color": "#FB5607", "ls": "-."},
    "DryAir": {"label": "Dry Air", "delta": 0.0279, "color": "#8338EC", "ls": ":"},
}


# ════════════════════════════════════════════════════════════════════
# FÍSICA — MATRIZ DE FASE DE RAYLEIGH DEPOLARIZADA  [ec. (5)]
# ════════════════════════════════════════════════════════════════════
#
#  Nomenclatura de Stokes adoptada:
#    I  ↔  P₁₁  (intensidad total)
#    Q  ↔  P₁₂  (pol. lineal horizontal/vertical)
#    U  ↔  P₃₃  (pol. lineal a 45°)
#    V  ↔  P₄₄  (pol. circular)
#
#  La función de fase se denota a₁(Θ) ≡ P₁₁(Θ)  (notación estándar
#  en transferencia radiativa, e.g. Hovenier & van der Mee 1983).
# ════════════════════════════════════════════════════════════════════

def rayleigh_phase_matrix(Theta, delta):
    """
    Implementa la matriz de fase de Rayleigh con depolarización:

        P_r(Θ) = [3(1-δ) / 4(1+δ/2)] · M(Θ, δ)

        M = ⎡ cos²Θ+1+2δ/(1-δ)   cos²Θ-1           0                    0             ⎤
            ⎢ cos²Θ-1             cos²Θ+1           0                    0             ⎥
            ⎢ 0                   0              2cosΘ                   0             ⎥
            ⎣ 0                   0                  0   2(1-3δ)/(1-δ)·cosΘ            ⎦

    Retorna array (4, 4, N_theta).

    Equivalencia con parámetros de Stokes:
        M[0,0] = a₁(Θ)  ← función de fase (antes P₁₁)
        M[0,1] = M[1,0] ← elemento Q  (antes P₁₂)
        M[2,2]          ← elemento U  (antes P₃₃)
        M[3,3]          ← elemento V  (antes P₄₄)
    """
    c2 = np.cos(Theta)**2
    c  = np.cos(Theta)
    N  = len(Theta)

    prefactor = (3.0 * (1.0 - delta)) / (4.0 * (1.0 + delta / 2.0))

    P = np.zeros((4, 4, N))
    P[0, 0] = c2 + 1.0 + 2.0*delta / (1.0 - delta)   # a₁  (= I)
    P[0, 1] = c2 - 1.0                                 # Q
    P[1, 0] = c2 - 1.0                                 # Q (simétrico)
    P[1, 1] = c2 + 1.0                                 # a₁ - 2δ/(1-δ)  (diag)
    P[2, 2] = 2.0 * c                                  # U
    P[3, 3] = 2.0 * ((1.0 - 3.0*delta) / (1.0 - delta)) * c  # V

    P *= prefactor
    return P


def compute_all(Theta, delta):
    """
    Calcula a₁, PDF, CDF, DoLP y elementos de Stokes para un gas.

    Retorna dict con:
      P    : matriz 4×4 completa  (4, 4, N)
      a1   : función de fase a₁   (N,)       ← antes P11
      pdf  : densidad de prob.    (N,)        ∫pdf dΘ = 1
      cdf  : distribución acum.   (N,)        0 → 1
      DoLP : grado pol. lineal    (N,)        = −Q/a₁
      Qr   : Q/a₁                 (N,)
      Ur   : U/a₁                 (N,)
      Vr   : V/a₁                 (N,)
    """
    P  = rayleigh_phase_matrix(Theta, delta)
    a1 = P[0, 0]                        # función de fase a₁

    # PDF = a₁(Θ)·sinΘ  (jacobiano esférico), renormalizada por seguridad numérica
    pdf_raw = a1 * np.sin(Theta)
    norm    = np.trapezoid(pdf_raw, Theta)
    pdf     = pdf_raw / norm

    # CDF trapezoidal acumulada
    cdf = np.zeros_like(pdf)
    for i in range(1, len(Theta)):
        cdf[i] = cdf[i-1] + 0.5*(pdf[i-1]+pdf[i])*(Theta[i]-Theta[i-1])
    cdf /= cdf[-1]

    safe = np.where(np.abs(a1) > 1e-30, a1, 1.0)

    return {
        "P"  : P,
        "a1" : a1,
        "pdf": pdf,
        "cdf": cdf,
        "DoLP": -P[0, 1] / safe,            # Degree of Linear Polarization
        "Qr" : P[0, 1] / safe,              # Q / a₁
        "Ur" : P[2, 2] / safe,              # U / a₁
        "Vr" : P[3, 3] / safe,              # V / a₁
    }


# ════════════════════════════════════════════════════════════════════
# PLOT 1 — FUNCIÓN DE FASE + PDF + CDF  (un gráfico por gas, 3 paneles)
# ════════════════════════════════════════════════════════════════════

def plot_a1_pdf_cdf(Theta, data, gas_key, gas_info):
    """
    Un solo gráfico con 3 paneles para un gas:
      Panel superior  : a₁(Θ) — función de fase (escala log)
      Panel central   : pdf(Θ) = a₁·sinΘ  normalizada
      Panel inferior  : CDF(Θ) con cuartiles Q25/Q50/Q75
    """
    theta_deg = np.degrees(Theta)
    a1    = data["a1"]
    pdf   = data["pdf"]
    cdf   = data["cdf"]
    delta = gas_info["delta"]
    label = gas_info["label"]
    color = gas_info["color"]

    norm_check  = float(np.trapezoid(pdf, Theta))
    mean_theta  = float(np.degrees(np.trapezoid(Theta * pdf, Theta)))
    g           = float(np.trapezoid(np.cos(Theta) * pdf, Theta))

    fig = plt.figure(figsize=(14, 18))
    fig.suptitle(
        f"Rayleigh Scattering molecular — {label}  (δ = {delta})",
        fontweight='bold', y=1.02
    )
    gs = gridspec.GridSpec(3, 1, hspace=0.50, top=0.91, bottom=0.05,
                           height_ratios=[1.3, 1, 1])

    ax_a1  = fig.add_subplot(gs[0], projection='polar')
    ax_pdf = fig.add_subplot(gs[1])
    ax_cdf = fig.add_subplot(gs[2])

    # ── Panel 1: a₁(Θ) polar 0°–360° ────────────────────────────
    a1_rel = a1 / a1.max()
    theta_full = np.concatenate([Theta, 2*np.pi - Theta[::-1]])
    a1_full    = np.concatenate([a1_rel, a1_rel[::-1]])
    ax_a1.plot(theta_full, a1_full, color=color, lw=2.5)
    ax_a1.fill_between(theta_full, a1_full, alpha=0.12, color=color)
    ax_a1.set_theta_zero_location('N')
    ax_a1.set_theta_direction(-1)
    ax_a1.set_title("Función de fase  a₁(Θ)  [polar, escala lineal]", pad=20)

    # ── Panel 2: PDF ─────────────────────────────────────────────
    ax_pdf.plot(theta_deg, pdf, color=color, lw=2.5)
    ax_pdf.fill_between(theta_deg, pdf, alpha=0.18, color=color)
    ax_pdf.axvline(90, color='gray', lw=1.2, ls='--', alpha=0.7, label="Θ = 90°")
    ax_pdf.axvline(mean_theta, color=color, lw=1.5, ls=':',
                   label=f"⟨Θ⟩ = {mean_theta:.1f}°")
    ax_pdf.set_title("Densidad de probabilidad  pdf(Θ) = a₁(Θ) · sinΘ")
    ax_pdf.set_ylabel("pdf(Θ)  [rad⁻¹]")
    ax_pdf.set_xlabel("Ángulo de scattering Θ (°)")
    ax_pdf.set_xlim(0, 180)
    ax_pdf.grid(True, alpha=0.3)
    ax_pdf.legend()

    # ── Panel 3: CDF ─────────────────────────────────────────────
    ax_cdf.plot(theta_deg, cdf, color=color, lw=2.5)
    ax_cdf.fill_between(theta_deg, cdf, alpha=0.12, color=color)

    for q, q_ls in [(0.25, ':'), (0.50, '--'), (0.75, ':')]:
        theta_q = float(np.interp(q, cdf, Theta)) * 180/np.pi
        ax_cdf.axhline(q, color='gray', lw=1.0, ls=q_ls, alpha=0.6)
        ax_cdf.axvline(theta_q, color='gray', lw=1.0, ls=q_ls, alpha=0.6)
        ax_cdf.text(theta_q + 1.5, q + 0.018,
                    f"Q{int(q*100)} = {theta_q:.1f}°",
                    fontsize=18, color='dimgray')

    ax_cdf.set_title("Función de distribución acumulada  CDF(Θ)")
    ax_cdf.set_ylabel("CDF(Θ)")
    ax_cdf.set_xlabel("Ángulo de scattering Θ (°)")
    ax_cdf.set_xlim(0, 180)
    ax_cdf.set_ylim(0, 1.05)
    ax_cdf.grid(True, alpha=0.3)

    _save(f"{gas_key}_a1_pdf_cdf.png")


# ════════════════════════════════════════════════════════════════════
# PLOT 2 — ELEMENTOS DE STOKES I, Q, U, V  (un gráfico por gas)
# ════════════════════════════════════════════════════════════════════

def plot_stokes_elements(Theta, data, gas_key, gas_info):
    """
    Grafica los 4 parámetros de Stokes de la matriz de fase:

      I  = a₁(Θ)          función de fase (intensidad)
      Q  = P₁₂/a₁         polarización lineal H/V  (≤ 0 para Rayleigh)
      U  = P₃₃/a₁         polarización lineal 45°
      V  = P₄₄/a₁         polarización circular

    Los ratios Q/a₁, U/a₁, V/a₁ muestran la estructura de polarización
    independientemente de la intensidad absoluta.
    """
    theta_deg = np.degrees(Theta)
    delta = gas_info["delta"]
    label = gas_info["label"]
    color = gas_info["color"]

    a1 = data["a1"]
    Qr = data["Qr"]   # Q/a₁  = P₁₂/a₁
    Ur = data["Ur"]   # U/a₁  = P₃₃/a₁
    Vr = data["Vr"]   # V/a₁  = P₄₄/a₁

    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle(
        f"Parámetros de Stokes de la Matriz de Fase — {label}  (δ = {delta})",
        fontweight='bold', y=0.98
    )

    # ── I: a₁(Θ) polar ───────────────────────────────────────────
    # Reemplazar el subplot cartesiano por uno polar
    axes[0, 0].remove()
    ax_polar = fig.add_subplot(2, 2, 1, projection='polar')
    a1_rel = a1 / a1.max()
    theta_full = np.concatenate([Theta, 2*np.pi - Theta[::-1]])
    a1_full    = np.concatenate([a1_rel, a1_rel[::-1]])
    ax_polar.plot(theta_full, a1_full, color=color, lw=2.5)
    ax_polar.fill_between(theta_full, a1_full, alpha=0.12, color=color)
    ax_polar.set_theta_zero_location('N')
    ax_polar.set_theta_direction(-1)
    ax_polar.set_title("I = a₁(Θ) — Intensidad\n[polar, escala lineal]", pad=20)

    # ── Q: P₁₂/a₁ ───────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(theta_deg, Qr, color=color, lw=2.5)
    ax.fill_between(theta_deg, Qr, alpha=0.15, color=color)
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(90, color='gray', lw=1.0, ls='--', alpha=0.6)
    ax.set_title("Q / a₁  =  P₁₂ / a₁  —  Pol. lineal H/V")
    ax.set_ylabel("Q / a₁")
    ax.set_xlabel("Θ (°)")
    ax.set_xlim(0, 180)
    ax.set_ylim(-1.05, 0.05)
    ax.grid(True, alpha=0.3)
    # Anotar valor en 90°
    i90 = np.argmin(np.abs(Theta - np.pi/2))
    ax.annotate(f"  Q/a₁(90°) = {Qr[i90]:.4f}",
                xy=(90, Qr[i90]), fontsize=18, color='black')

    # ── U: P₃₃/a₁ ───────────────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(theta_deg, Ur, color=color, lw=2.5)
    ax.fill_between(theta_deg, Ur, alpha=0.15, color=color)
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(90, color='gray', lw=1.0, ls='--', alpha=0.6)
    ax.set_title("U / a₁  =  P₃₃ / a₁  —  Pol. lineal 45°")
    ax.set_ylabel("U / a₁")
    ax.set_xlabel("Θ (°)")
    ax.set_xlim(0, 180)
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.annotate(f"  U/a₁(90°) = {Ur[i90]:.4f}",
                xy=(90, Ur[i90]), fontsize=18, color='black')

    # ── V: P₄₄/a₁ ───────────────────────────────────────────────
    ax = axes[1, 1]
    ax.plot(theta_deg, Vr, color=color, lw=2.5)
    ax.fill_between(theta_deg, Vr, alpha=0.15, color=color)
    ax.axhline(0, color='black', lw=0.8)
    ax.axvline(90, color='gray', lw=1.0, ls='--', alpha=0.6)
    ax.set_title("V / a₁  =  P₄₄ / a₁  —  Pol. circular")
    ax.set_ylabel("V / a₁")
    ax.set_xlabel("Θ (°)")
    ax.set_xlim(0, 180)
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.annotate(f"  V/a₁(90°) = {Vr[i90]:.4f}",
                xy=(90, Vr[i90]), fontsize=18, color='black')

    # Nota al pie
    fig.text(
        0.5, 0.005,
        "U/a₁ ≠ V/a₁  cuando  δ > 0  →  la depolarización rompe la igualdad "
        "entre pol. lineal a 45° y pol. circular",
        ha='center', fontsize=17, style='italic', color='dimgray'
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    _save(f"{gas_key}_Stokes_IQUV.png")


# ════════════════════════════════════════════════════════════════════
# PLOT 3 — DoLP  (Degree of Linear Polarization)
# ════════════════════════════════════════════════════════════════════

def plot_dolp(Theta, data, gas_key, gas_info):
    """
    DoLP = Degree of Linear Polarization = −P₁₂/a₁ = −Q/a₁

    Interpretación física:
      DoLP(Θ) mide qué fracción de la luz dispersada está polarizada
      linealmente cuando la luz incidente NO está polarizada.
      DoLP = 0  →  luz no polarizada
      DoLP = 1  →  luz 100% polarizada linealmente
      Para Rayleigh clásico (δ=0): DoLP(90°) = 1.0 exactamente.
      Con depolarización (δ>0): DoLP_max = (1-δ)/(1+δ) < 1.
    """
    theta_deg = np.degrees(Theta)
    DoLP  = data["DoLP"]
    delta = gas_info["delta"]
    label = gas_info["label"]
    color = gas_info["color"]

    dolp_max_teo = (1 - delta) / (1 + delta)
    i_max = np.argmax(DoLP)

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.plot(theta_deg, DoLP, color=color, lw=2.5,
            label=f"{label}  (δ = {delta})")
    ax.fill_between(theta_deg, DoLP, alpha=0.15, color=color)

    ax.axhline(dolp_max_teo, color='black', lw=1.5, ls='--',
               label=f"DoLP_max teórico = (1−δ)/(1+δ) = {dolp_max_teo:.4f}")
    ax.axhline(1.0, color='gray', lw=1.0, ls=':', alpha=0.6,
               label="Rayleigh ideal (δ=0) → DoLP = 1.0")
    ax.axvline(90, color='gray', lw=1.0, ls='--', alpha=0.6)

    ax.scatter([theta_deg[i_max]], [DoLP[i_max]], color=color, s=120, zorder=5)
    ax.annotate(
        f"  máx = {DoLP[i_max]:.4f}  @  Θ = {theta_deg[i_max]:.0f}°",
        xy=(theta_deg[i_max], DoLP[i_max]),
        xytext=(theta_deg[i_max] + 5, DoLP[i_max] - 0.06),
        fontsize=20, color='black',
        arrowprops=dict(arrowstyle='->', color='black', lw=1.2)
    )

    ax.set_title(
        f"DoLP — Degree of Linear Polarization — {label}  (δ = {delta})\n"
        f"DoLP(Θ) = −Q / a₁ = −P₁₂ / a₁\n"
        f"Fracción de luz polarizada linealmente en el haz dispersado\n"
        f"(luz incidente no polarizada)"
    )
    ax.set_xlabel("Ángulo de scattering Θ (°)")
    ax.set_ylabel("DoLP(Θ)  [adimensional, 0–1]")
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

    plt.tight_layout()
    _save(f"{gas_key}_DoLP.png")


# ════════════════════════════════════════════════════════════════════
# PLOT 4 — COMPARATIVO TODOS LOS GASES
# ════════════════════════════════════════════════════════════════════

def plot_comparison(Theta, all_data):
    """
    a₁, PDF, CDF y DoLP para los 4 gases superpuestos en 4 paneles.
    """
    theta_deg = np.degrees(Theta)

    fig = plt.figure(figsize=(28.4, 16))  # 16:9
    fig.suptitle(
        "Rayleigh con Depolarización — Comparación de Gases\n"
        "N₂  ·  O₂  ·  CO₂  ·  Dry Air",
        fontweight='bold', y=1.01
    )
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.30,
                           top=0.91, bottom=0.06)

    ax_polar = fig.add_subplot(gs[0, 0], projection='polar')
    ax_pdf   = fig.add_subplot(gs[0, 1])
    ax_cdf   = fig.add_subplot(gs[1, 0])
    ax_dolp  = fig.add_subplot(gs[1, 1])
    axes_cart = [ax_pdf, ax_cdf, ax_dolp]

    for gas_key, gas_info in GASES.items():
        d   = all_data[gas_key]
        lbl = f"{gas_info['label']}  (δ={gas_info['delta']})"
        c   = gas_info["color"]
        ls  = gas_info["ls"]

        # a₁ polar 0°–360°
        a1_rel = d["a1"] / d["a1"].max()
        theta_full = np.concatenate([Theta, 2*np.pi - Theta[::-1]])
        a1_full    = np.concatenate([a1_rel, a1_rel[::-1]])
        ax_polar.plot(theta_full, a1_full, color=c, ls=ls, lw=2.5, label=lbl)

        ax_pdf.plot(theta_deg,  d["pdf"],  color=c, ls=ls, lw=2.5, label=lbl)
        ax_cdf.plot(theta_deg,  d["cdf"],  color=c, ls=ls, lw=2.5, label=lbl)
        ax_dolp.plot(theta_deg, d["DoLP"], color=c, ls=ls, lw=2.5, label=lbl)

    ax_polar.set_theta_zero_location('N')
    ax_polar.set_theta_direction(-1)
    ax_polar.set_title("a₁(Θ) — Función de fase [polar, escala lineal]", pad=20)
    ax_polar.legend(loc='lower right', fontsize=18)

    cfg = [
        ("pdf(Θ) = a₁·sinΘ  —  Densidad de probabilidad",
         "pdf(Θ)  [rad⁻¹]", "Ángulo de scattering Θ (°)", None),
        ("CDF(Θ)  —  Función de distribución acumulada",
         "CDF(Θ)", "Ángulo de scattering Θ (°)", (0, 1.05)),
        ("DoLP(Θ) = −Q/a₁  —  Degree of Linear Polarization",
         "DoLP(Θ)", "Ángulo de scattering Θ (°)", (-0.05, 1.05)),
    ]

    for ax, (title, ylabel, xlabel, ylim) in zip(axes_cart, cfg):
        ax.set_title(title, fontsize=22)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, 180)
        ax.axvline(90, color='gray', lw=1.0, ls='--', alpha=0.5)
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(loc='upper right', ncol=2, fontsize=18)
        if ylim:
            ax.set_ylim(ylim)

    # Líneas de cuartiles en CDF
    for q, ql in [(0.25, ':'), (0.50, '--'), (0.75, ':')]:
        ax_cdf.axhline(q, color='gray', lw=0.8, ls=ql, alpha=0.5)

    ax_dolp.axhline(0, color='black', lw=0.5)

    _save("comparison_all_gases.png")


def plot_dolp_max_vs_delta(all_data):
    """
    Curva teórica DoLP_max = (1-δ)/(1+δ) y los 4 gases marcados.
    """
    delta_range = np.linspace(0, 0.15, 400)
    dolp_curve  = (1 - delta_range) / (1 + delta_range)

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.plot(delta_range, dolp_curve, color='black', lw=2.5,
            label="DoLP_max = (1−δ) / (1+δ)")
    ax.fill_between(delta_range, dolp_curve, 0.8, alpha=0.05, color='black')
    ax.axhline(1.0, color='gray', lw=1.2, ls='--', alpha=0.6,
               label="Rayleigh ideal (δ→0) → DoLP = 1")

    for gas_key, gas_info in GASES.items():
        d  = gas_info["delta"]
        dm = (1 - d) / (1 + d)
        ax.scatter([d], [dm], color=gas_info["color"], s=160, zorder=5)
        ax.annotate(
            f"  {gas_info['label']}\n  δ = {d},  DoLP_max = {dm:.4f}",
            xy=(d, dm),
            xytext=(d + 0.004, dm - 0.045),
            fontsize=18, color=gas_info["color"],
        )

    ax.set_title(
        "DoLP_max  =  (1−δ) / (1+δ)  vs  factor de depolarización δ\n"
        "DoLP (Degree of Linear Polarization): máximo a Θ = 90°"
    )
    ax.set_xlabel("Factor de depolarización δ")
    ax.set_ylabel("DoLP máximo  @  Θ = 90°")
    ax.set_xlim(0, 0.12)
    ax.set_ylim(0.83, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=20)

    plt.tight_layout()
    _save("DoLP_max_vs_delta.png")


def plot_mc_validation(Theta, all_data, N_samples=30000):
    """
    Histograma Monte Carlo vs PDF teórica para los 4 gases (2×2).
    """
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle(
        f"Validación del Muestreo Monte Carlo — Rayleigh\n"
        f"({N_samples:,} muestras por gas)",
        fontweight='bold'
    )
    axes = axes.ravel()

    for ax, (gas_key, gas_info) in zip(axes, GASES.items()):
        d     = all_data[gas_key]
        color = gas_info["color"]
        label = gas_info["label"]
        delta = gas_info["delta"]

        U      = rng.uniform(0, 1, N_samples)
        thetas = np.interp(U, d["cdf"], Theta)

        counts, edges = np.histogram(thetas, bins=100,
                                     range=(0, np.pi), density=True)
        centers = 0.5*(edges[:-1]+edges[1:])

        ax.bar(np.degrees(centers), counts,
               width=np.degrees(edges[1]-edges[0]),
               alpha=0.45, color=color, label="Muestras MC")
        ax.plot(np.degrees(Theta), d["pdf"], color=color, lw=2.5,
                label="PDF teórica  (a₁·sinΘ)")

        mean_mc = np.degrees(np.mean(thetas))
        ax.axvline(mean_mc, color='black', lw=1.5, ls='--',
                   label=f"⟨Θ⟩_MC = {mean_mc:.1f}°")

        ax.set_title(f"{label}  (δ = {delta})", fontsize=22)
        ax.set_xlabel("Θ (°)")
        ax.set_ylabel("Densidad")
        ax.set_xlim(0, 180)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=18)

    plt.tight_layout()
    _save("MC_validation_all.png")


# ════════════════════════════════════════════════════════════════════
# RESUMEN NUMÉRICO EN CONSOLA
# ════════════════════════════════════════════════════════════════════

def print_summary(Theta, all_data):
    print("="*76)
    print(f"  {'RAYLEIGH CON DEPOLARIZACIÓN — RESUMEN NUMÉRICO':^74}")
    print("="*76)
    print(f"  {'Gas':<12} {'δ':>7} {'DoLP_max':>11} {'g=⟨cosΘ⟩':>11} "
          f"{'Q25':>8} {'Q50':>8} {'Q75':>8} {'∫pdf':>10}")
    print("-"*76)

    for gas_key, gas_info in GASES.items():
        d     = all_data[gas_key]
        delta = gas_info["delta"]
        pdf   = d["pdf"]
        cdf   = d["cdf"]

        dolp_max = (1 - delta) / (1 + delta)
        g        = float(np.trapezoid(np.cos(Theta)*pdf, Theta))
        norm     = float(np.trapezoid(pdf, Theta))
        q25      = float(np.interp(0.25, cdf, Theta)) * 180/np.pi
        q50      = float(np.interp(0.50, cdf, Theta)) * 180/np.pi
        q75      = float(np.interp(0.75, cdf, Theta)) * 180/np.pi

        print(f"  {gas_info['label']:<12} {delta:>7.4f} {dolp_max:>11.4f} "
              f"{g:>11.4f} {q25:>7.2f}° {q50:>7.2f}° {q75:>7.2f}° {norm:>10.8f}")

    print("="*76)
    print()
    print("  Física:")
    print("  · a₁(Θ) ≡ P₁₁(Θ)  — función de fase (notación estándar en")
    print("    transferencia radiativa, Hovenier & van der Mee 1983)")
    print("  · g = ⟨cosΘ⟩ = 0 siempre: Rayleigh es simétrico atrás/adelante")
    print("  · DoLP = Degree of Linear Polarization = −Q/a₁ = −P₁₂/a₁")
    print("    DoLP_max = (1−δ)/(1+δ) < 1 por la anisotropía molecular")
    print("  · U/a₁ ≠ V/a₁ cuando δ > 0 (depolarización rompe P₃₃ = P₄₄)")
    print()


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    Theta = np.linspace(0, np.pi, 3000)

    # Pre-calcular
    all_data = {k: compute_all(Theta, v["delta"]) for k, v in GASES.items()}

    print_summary(Theta, all_data)

    # ── Plots individuales por gas ────────────────────────────────
    for gas_key, gas_info in GASES.items():
        print(f"\n── {gas_info['label']}  (δ = {gas_info['delta']}) ──")
        d = all_data[gas_key]
        plot_a1_pdf_cdf       (Theta, d, gas_key, gas_info)   # a₁ + PDF + CDF
        plot_stokes_elements  (Theta, d, gas_key, gas_info)   # I, Q, U, V
        plot_dolp             (Theta, d, gas_key, gas_info)   # DoLP explicado

    # ── Plots comparativos ────────────────────────────────────────
    print("\n── Plots comparativos ──")
    plot_comparison       (Theta, all_data)
    plot_dolp_max_vs_delta(all_data)
    plot_mc_validation    (Theta, all_data, N_samples=30000)

    # ── Inventario ────────────────────────────────────────────────
    files = sorted(os.listdir(OUTPUT_DIR))
    print(f"\n{'─'*54}")
    print(f"  {len(files)} archivos en  Rayleigh_results/")
    print(f"{'─'*54}")
    for f in files:
        kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024
        print(f"  {f:<46}  {kb:6.1f} KB")
    print(f"{'─'*54}\n")