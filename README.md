# Monte Carlo — Transferencia Radiativa en la Atmósfera

Simulación Monte Carlo del transporte de fotones polarizados a través de una atmósfera con scattering de **Rayleigh** (molecular) y **Mie** (aerosoles), incluyendo absorción y el formalismo completo de Stokes–Mueller.

Desarrollado como proyecto del curso de **Métodos Numéricos** (Maestría).

---

## Estructura del proyecto

```
Monte_carlo_radiative_transfer/
│
├── Mie_scattering.py                          # Teoría de Mie: coeficientes, funciones de fase, PDF
├── Rayleigh_scattering.py                     # Rayleigh con depolarización: matriz de fase, Stokes, DoLP
│
├── MC_single_scattering.py                    # MC con scattering simple (Rayleigh o Mie)
├── MC_scattering_integrado.py                 # MC con scattering múltiple (sin polarización)
├── MC_scattering_integrado_con_polarizacion.py # MC con scattering múltiple + polarización (Stokes–Mueller)
├── MC_scattering_con_absorcion.py             # MC con scattering múltiple + absorción + polarización
├── MC_cinco_capas.py                          # MC en 5 capas atmosféricas (0–85 km)
├── MC_cinco_capas_multiwave.py                # MC multi-longitud de onda (440, 500, 675 nm) con datos AERONET
│
├── datos_aeronet/
│   └── Madrid_AOD_L2.csv                      # Datos AERONET Level 2.0 (Madrid)
│
├── Informe_metodos_opticos.pdf                # Informe del proyecto
│
├── Rayleigh_results/                          # Resultados: Rayleigh (funciones de fase, DoLP, validación MC)
├── MC_single_scattering_results/              # Resultados: scattering simple
├── MC_integrado_results/                      # Resultados: scattering múltiple
├── MC_absorcion_results/                      # Resultados: scattering con absorción
├── MC_multiwave_results/                      # Resultados: simulación multi-longitud de onda
├── Resultados_modelo_phase_1/                 # Resultados: modelos de fase iniciales
│
├── requirements.txt
└── .gitignore
```

## Física implementada

### Scattering de Mie
- Coeficientes de Mie (aₙ, bₙ) mediante funciones de Riccati–Bessel y la log-derivada de Wiscombe.
- Funciones de amplitud S₁(θ), S₂(θ) y la matriz de Mueller completa.
- Eficiencias de extinción, scattering y absorción (Qext, Qsca, Qabs).
- Albedo de scattering simple (SSA).

### Scattering de Rayleigh
- Matriz de fase 4×4 con factor de depolarización δ.
- Gases atmosféricos: N₂, O₂, CO₂, aire seco.
- Grado de polarización lineal: DoLP = (1−δ)/(1+δ).

### Transporte Monte Carlo
- Muestreo de camino libre medio exponencial.
- Muestreo angular por inversión de CDF (Rayleigh y Mie).
- Propagación del vector de Stokes completo (I, Q, U, V) mediante matrices de Mueller.
- Rotación del plano de scattering y actualización de la base de polarización.
- Absorción estocástica mediante SSA (Russian roulette implícito).

### Modelo atmosférico de 5 capas
| Capa | Altitud | Tipo |
|------|---------|------|
| 1 | 0–2 km | Capa límite — aerosoles (Mie) |
| 2 | 2–6 km | Troposfera libre — mixto (Rayleigh + Mie) |
| 3 | 6–12 km | Troposfera alta — molecular (Rayleigh) |
| 4 | 12–50 km | Estratosfera — molecular (Rayleigh) |
| 5 | 50–85 km | Mesosfera — molecular (Rayleigh) |

### Multi-longitud de onda
- Canales AERONET: 440 nm (azul), 500 nm (verde), 675 nm (rojo).
- Escalamiento Rayleigh con ley λ⁻⁴.
- Parametrización de aerosoles con AOD, SSA e índice de refracción desde datos AERONET (Madrid, Level 2.0).

---

## Simulación multi-longitud de onda (`MC_cinco_capas_multiwave.py`)

Este es el script principal y más completo del proyecto. Ejecuta una simulación Monte Carlo polarizada para tres longitudes de onda simultáneamente sobre el modelo atmosférico de 5 capas, usando datos reales de la red AERONET.

### Flujo de ejecución

1. **Lectura de datos AERONET**: Carga el archivo `datos_aeronet/Madrid_AOD_L2.csv` (AOD Direct Sun, Level 2.0). Si no existe, usa valores por defecto de literatura. Soporta tres modos de selección: día más cercano al promedio, día con mayor AOD, o promedio de todos los días.

2. **Construcción de capas por λ**: Para cada longitud de onda (440, 500, 675 nm) la función `build_layers_for_wavelength()` genera las 5 capas atmosféricas con:
   - Coeficientes Rayleigh escalados con la ley (550/λ)⁴.
   - AOD columnar distribuido: 85% en capa límite (0–2 km), 15% en troposfera libre (2–6 km).
   - **Capa 1** (mixta): 3 especies de aerosoles con propiedades ópticas distintas por λ:
     - Sulfatos/orgánicos modo fino (60%): r = 0.15 µm, SSA ~ 0.99
     - Polvo mineral modo grueso (25%): r = 1.5 µm, SSA ~ 0.90–0.95
     - Carbono negro/hollín (15%): r = 0.05 µm, SSA ~ 0.20–0.25
   - **Capa 2** (mixta): Rayleigh + aerosol promedio AERONET (r_eff, SSA, índice de refracción complejo).
   - **Capas 3–5** (Rayleigh puro): solo scattering molecular con coeficientes decrecientes con la altitud.

3. **Simulación MC** (por cada λ): Lanza `N_PHOTONS` fotones desde z = 90 km con ángulo cenital solar configurable (por defecto 30°). Cada fotón se propaga capa por capa con:
   - Muestreo exponencial del camino libre medio (MFP = 1/µ_ext).
   - Selección estocástica Rayleigh vs. Mie en capas mixtas.
   - Selección de especie de aerosol en capa 1 (por fracciones).
   - Muestreo angular por inversión de CDF de la función de fase correspondiente.
   - Propagación del vector de Stokes (I, Q, U, V) mediante matrices de Mueller con rotación del plano de scattering.
   - Absorción estocástica: en cada evento de scattering, el fotón se absorbe con probabilidad (1 − SSA).

4. **Clasificación de fotones**: Al salir de la atmósfera (o ser absorbidos), cada fotón se clasifica como:
   - `Esp_adel`: esparcido hacia adelante (sale por z = 0 con al menos 1 evento de scattering).
   - `Trans`: transmitido directo (sale por z = 0 sin scattering).
   - `Esp_atras`: retro-esparcido (sale por z = 85 km).
   - `lateral`: escapa por los bordes laterales (±XY_LIMIT).
   - `absorbed`: absorbido dentro de una capa (se registra en cuál).

5. **Generación de figuras**: Se producen ~14 tipos de gráficos comparativos y por longitud de onda individual:

### Salidas generadas

| Figura | Descripción |
|--------|-------------|
| Profundidades ópticas por capa | τ por capa y por λ, mostrando la dependencia espectral |
| Funciones de fase comparadas | Mie (por especie) y Rayleigh en coordenadas polares, con zoom al forward lobe |
| CDF de funciones de fase | Distribuciones acumuladas para muestreo angular |
| Estadísticas de salida | Barras agrupadas: % transmitido, reflejado, lateral, absorbido por λ |
| Absorción por capa | Distribución de fotones absorbidos en cada capa por λ |
| Distribución angular de salida | Fotones esparcidos adelante y retro-esparcidos vs. ángulo cenital |
| Ángulos proyectados (θ_x, θ_y) | Mapas 2D de densidad angular de salida |
| Distribución espacial hexbin | Posición (x, y) de salida de los fotones |
| XY esparcido adelante vs. atrás | Comparación espacial de las dos componentes |
| Elementos de la matriz de Mueller | F₁₁, −F₁₂/F₁₁ (DoLP), F₃₃/F₁₁, F₃₄/F₁₁ por especie |
| Polarización comparativa | DoLP y AoLP promedio vs. λ para esparcidos adelante y retro-esparcidos |
| Trayectorias por capa | Segmentos de trayectoria dentro de cada capa (2D y 3D) |
| Concentración del haz | Perfil radial, RMS del radio, envolvente del cono P90 |
| Trayectorias 3D interactivas | Archivos HTML con Plotly: rotación 3D de trayectorias con capas y conos |
| Mapas de Stokes interactivos | HTML con Q/I, U/I, V/I espacialmente resueltos |
| Conos P90 por capa | Visualización del camino óptico capa a capa con áreas transversales |
| Polarización por capa | DoLP y orientación del plano de polarización dentro del cono P90 |

### Estructura de resultados

```
MC_multiwave_results/
├── comparison_*.png              # Figuras comparativas (3λ)
├── 440nm/                        # Resultados individuales λ = 440 nm
│   ├── trayectorias/             # 3D completas, por capa, por tipo de salida
│   ├── conos/                    # Cono P90 por capa, perfiles, áreas
│   ├── concentracion/            # Envolvente 3D, densidad XY, RMS
│   ├── polarizacion/             # DoLP, AoLP, Stokes Q/I, U/I, V/I
│   └── distribucion_salida/      # Hexbin, ángulos proyectados
├── 500nm/                        # Ídem para λ = 500 nm
└── 675nm/                        # Ídem para λ = 675 nm
```

### Parámetros configurables

Los parámetros se encuentran al inicio del script:

| Parámetro | Valor por defecto | Descripción |
|-----------|-------------------|-------------|
| `N_PHOTONS` | 200,000 | Fotones por longitud de onda |
| `MAX_SCATTERS` | 500 | Máximo de eventos de scattering por fotón |
| `SOLAR_ZENITH_DEG` | 30° | Ángulo cenital solar (0° = mediodía) |
| `SOLAR_AZIMUTH_DEG` | 0° | Ángulo azimutal solar |
| `Z_SOURCE` | 90 km | Altitud de la fuente |
| `XY_LIMIT` | 200 km | Dominio lateral (±200 km) |
| `CONE_PCT` | 90 | Percentil del cono para análisis de concentración |

Los datos AERONET (`AERONET_CONFIG`) se pueden modificar directamente o reemplazar cargando un archivo CSV con `parse_aeronet_aod()` o `parse_aeronet_inversion()`.

### Dependencias entre scripts

```
MC_cinco_capas_multiwave.py
  └── MC_cinco_capas.py          (simulación MC multicapa, plots individuales)
        └── MC_scattering_con_absorcion.py  (física Mie/Rayleigh, Mueller, helpers MC)
```

Los tres archivos deben estar en el mismo directorio.

---

## Requisitos

- Python 3.9+
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7
- Plotly (opcional, para figuras 3D interactivas en HTML)
- Pandas (opcional, para leer archivos AERONET con `parse_aeronet_aod()`)

```bash
pip install -r requirements.txt
```

## Uso

Cada script puede ejecutarse de forma independiente:

```bash
# Funciones de fase de Mie
python Mie_scattering.py

# Rayleigh con depolarización (N₂, O₂, CO₂, aire seco)
python Rayleigh_scattering.py

# MC scattering simple
python MC_single_scattering.py

# MC scattering múltiple (sin / con polarización)
python MC_scattering_integrado.py
python MC_scattering_integrado_con_polarizacion.py

# MC con absorción
python MC_scattering_con_absorcion.py

# Modelo de 5 capas atmosféricas
python MC_cinco_capas.py

# Simulación multi-longitud de onda con datos AERONET (script principal)
python MC_cinco_capas_multiwave.py
```

Los parámetros de simulación (número de fotones, MFP, geometría, tipo de scattering) se configuran como constantes al inicio de cada script.

## Resultados

Los scripts generan automáticamente figuras en sus respectivas carpetas de salida:

- **Trayectorias 3D** de los fotones en la atmósfera (estáticas PNG e interactivas HTML).
- **Distribuciones angulares** de salida (transmitidos, reflejados, scattering lateral).
- **Estadísticas de salida**: fracciones transmitida, reflejada, absorbida y lateral.
- **Mapas de polarización**: parámetros de Stokes (I, Q, U, V) espacialmente resueltos.
- **Funciones de fase**: Rayleigh y Mie en coordenadas polares con CDF.
- **Elementos de la matriz de Mueller**: F₁₁, −F₁₂/F₁₁, F₃₃/F₁₁, F₃₄/F₁₁ por especie de aerosol.
- **Concentración del haz**: perfiles radiales, RMS, envolventes 3D del cono P90.
- **Validación Monte Carlo**: histogramas vs. PDF teórica.

## Referencia

- Bohren, C. F. & Huffman, D. R. (1983). *Absorption and Scattering of Light by Small Particles*.
- Hovenier, J. W. & van der Mee, C. V. M. (1983). Fundamental relationships relevant to the transfer of polarized light in a scattering atmosphere.
- Dubovik, O. et al. (2002). Variability of absorption and optical properties of key aerosol types.
- Holben, B. N. et al. (1998). AERONET — A federated instrument network and data archive.
