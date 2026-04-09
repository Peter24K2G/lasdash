# Metodología WSI — Well Suitability Index para CCUS

## 1. Introducción

El **WSI (Well Suitability Index)** es un índice multicriterio diseñado para
evaluar la aptitud de un pozo para almacenamiento geológico de CO₂ (CCUS),
utilizando **exclusivamente la información contenida en los archivos LAS**
(curvas de registro + encabezados).

No se requieren parámetros manuales externos (cemento, casing, InSAR, GRACE,
distancia a fuente). Los únicos parámetros configurables son constantes
petrofísicas estándar:

| Parámetro | Default | Descripción |
|---|---|---|
| Método Vsh | Larionov Terciario | Corrección de GR para arcillosidad |
| ρ_matrix | 2.65 g/cc | Densidad de matriz (arenisca) |
| ρ_fluid | 1.00 g/cc | Densidad del fluido |
| Sw_irr | 0.15 | Saturación de agua irreducible |
| Vsh cutoff | 0.50 | Límite neto/bruto (arena vs arcilla) |
| Rw | 0.05 Ω·m | Resistividad del agua de formación |

---

## 2. Fórmula General

$$
\text{WSI} = \text{DCS} \times \left(
  0.30 \cdot I_{\text{cap}} +
  0.35 \cdot I_{\text{seal}} +
  0.15 \cdot I_{\text{well}} +
  0.20 \cdot I_{\text{pres}}
\right)
$$

Donde:
- **I_cap** ∈ [0, 1] — Capacidad e inyectabilidad del reservorio
- **I_seal** ∈ [0, 1] — Calidad del sello / contención
- **I_well** ∈ [0, 1] — Condición del pozo y calidad de los datos
- **I_pres** ∈ [0, 1] — Indicadores de presión y fluidos
- **DCS** ∈ [0.5, 1.0] — Score de confianza en los datos

### Pesos

| Sub-índice | Peso | Justificación |
|---|---|---|
| I_cap | 0.30 | Capacidad de almacenamiento es esencial |
| I_seal | 0.35 | La contención es el criterio más crítico para seguridad (Bachu, 2003) |
| I_well | 0.15 | Condición del pozo afecta riesgo de fuga |
| I_pres | 0.20 | Estado de presión determina factibilidad de inyección |

### Categorías WSI

| WSI | Categoría | Color |
|---|---|---|
| ≥ 0.80 | Excelente | Verde claro |
| ≥ 0.60 | Bueno | Verde |
| ≥ 0.40 | Moderado | Naranja |
| ≥ 0.20 | Pobre | Rojo |
| < 0.20 | No viable | Rojo oscuro |

---

## 3. Sub-índice I_cap — Capacidad e Inyectabilidad

Evalúa la capacidad del reservorio para almacenar e inyectar CO₂.

### Componentes

| Componente | Peso | Rango pobre → excelente | Fuente LAS |
|---|---|---|---|
| Porosidad efectiva (φ_e) | 0.30 | 5% → 20% | GR + RHOB + NPHI |
| Permeabilidad (k Coates) | 0.25 | 1 mD → 100 mD (log) | φ_e + Sw_irr |
| Espesor neto (h_net) | 0.25 | 5 m → 40 m | NTG × intervalo |
| Ventana de profundidad | 0.20 | Ver abajo | Curva de profundidad |

### Cálculos petrofísicos

1. **Vsh (Volumen de arcilla)**:
   $$I_{GR} = \frac{GR - GR_{min}}{GR_{max} - GR_{min}}$$
   
   Larionov Terciario: $V_{sh} = 0.083 \times (2^{3.7 \cdot I_{GR}} - 1)$

2. **Porosidad por densidad**:
   $$\phi_D = \frac{\rho_{matrix} - \rho_{log}}{\rho_{matrix} - \rho_{fluid}}$$

3. **Porosidad neutrón-densidad** (cuando ambas disponibles):
   $$\phi_{ND} = \sqrt{\frac{\phi_N^2 + \phi_D^2}{2}}$$

4. **Porosidad efectiva**:
   $$\phi_e = \phi_T \times (1 - V_{sh})$$

5. **Permeabilidad (Coates)**:
   $$k = \left(\frac{100 \cdot \phi_e^2 \cdot (1 - S_{wirr})}{S_{wirr}}\right)^2$$

6. **Net-to-Gross**:
   $$NTG = \frac{\text{muestras con } V_{sh} < \text{cutoff}}{\text{total muestras}}$$

### Ventana de profundidad (CO₂ supercrítico)

El CO₂ alcanza estado supercrítico por encima de ~800 m. Profundidades
excesivas (> 3000 m) implican costos mayores:

- 800 – 3000 m → score = 1.0
- < 800 m → lineal de 300 m (0.0) a 800 m (1.0)
- > 3000 m → lineal de 3000 m (1.0) a 5000 m (0.0)

---

## 4. Sub-índice I_seal — Calidad del Sello

Evalúa la capacidad de contención usando análisis de Vsh.

### Componentes

| Componente | Peso | Rango pobre → excelente | Fuente LAS |
|---|---|---|---|
| Espesor máximo sello | 0.35 | 10 m → 80 m | Análisis Vsh vs profundidad |
| Número de barreras | 0.20 | 0→0, 1→0.3, 2→0.6, ≥3→1.0 | Conteo de intervalos arcillosos |
| Fracción sello/total | 0.25 | 20% → 60% | 1 − NTG |
| Vsh promedio del sello | 0.20 | 0.60 → 0.85 | Promedio de Vsh en intervalos sello |

### Metodología de detección de sellos

Se identifican intervalos continuos donde $V_{sh} \geq$ cutoff. Cada intervalo
constituye una "barrera de sello". Se calcula:

1. **h_seal_max**: espesor (en metros) de la barrera más gruesa
2. **n_barriers**: número total de barreras
3. **seal_ratio**: fracción de la columna total que es arcilla (= 1 − NTG)
4. **vsh_seal_avg**: Vsh promedio dentro de los intervalos de sello

Más barreras y mayor espesor = mejor contención para CO₂.

---

## 5. Sub-índice I_well — Condición del Pozo

Evalúa la integridad del pozo y la completitud de los datos.

### Componentes

| Componente | Peso | Criterio | Fuente LAS |
|---|---|---|---|
| Washout (%) | 0.30 | 0% → 1.0, 40% → 0.0 (invertido) | CALI vs BIT × 1.15 |
| Antigüedad | 0.25 | ≥2000→1.0, 1990-2000→0.8, 1970-1990→0.5, <1970→0.3 | Header/filename |
| CBL disponible | 0.20 | Sí → 1.0, No → 0.4 | Familia cement_bond |
| Cobertura de curvas | 0.25 | n_familias / 7 | Familias clave presentes |

### Washout (derrumbe)

Se calcula el porcentaje de muestras donde el caliper excede el tamaño de
broca por más de 15%:

$$\text{Washout \%} = \frac{\text{muestras con } CALI > BIT \times 1.15}{\text{total muestras}} \times 100$$

Un washout alto indica inestabilidad del pozo y mayor riesgo de fuga.
Si no hay datos de caliper, se asigna un score neutro de 0.6.

### Familias clave (7 total)

1. gamma_ray (GR)
2. density (RHOB)
3. neutron (NPHI)
4. sonic (DT)
5. resistivity (RT)
6. pressure (RFT/MDT)
7. caliper (CALI)

---

## 6. Sub-índice I_pres — Presión y Fluidos

Evalúa la factibilidad de inyección basándose en presión y saturación.

### Componentes

| Componente | Peso | Criterio | Fuente LAS |
|---|---|---|---|
| Presión directa | 0.35 | Sí → 1.0, No → 0.3 | Curvas RFT/MDT |
| Sw reservorio | 0.35 | ≥0.7 → 1.0, 0.3-0.7 → lineal, <0.3 → 0.2 | Archie (RT, φe, Rw) |
| Estado de presión | 0.30 | Depleted → 0.9, Normal → 0.7, Overpressured → 0.4 | Análisis gradiente |

### Saturación de agua (Archie)

$$S_w = \left(\frac{a \cdot R_w}{\phi^m \cdot R_t}\right)^{1/n}$$

Con parámetros por defecto: a=1, m=2, n=2.

Se calcula **solo en zonas reservorio** (donde $V_{sh}$ < cutoff):
- **Sw alto (> 0.7)**: acuífero → más espacio para CO₂ → score alto
- **Sw bajo (< 0.3)**: zona con hidrocarburo → menos espacio → score bajo

### Estado de presión

Si hay datos de presión directa, se puede clasificar el reservorio como:
- **Depleted/Sub-hydrostatic** (score 0.9): hay espacio de presión para inyectar
- **Normal/Hydrostatic** (score 0.7): condiciones estándar
- **Overpressured** (score 0.4): inyección más difícil y riesgosa

Si no hay datos de presión → UNKNOWN (score 0.5).

---

## 7. DCS — Data Confidence Score

Penaliza pozos con información escasa. DCS ∈ [0.50, 1.0].

### Composición

| Factor | Contribución | Detalle |
|---|---|---|
| Base | 0.50 | Mínimo garantizado |
| Familias clave | +0.04 cada una (max +0.28) | 7 familias verificadas |
| Total curvas | +0.07 max | n_curves / 20 × 0.07 |
| Antigüedad | +0.10 max | ≥2010: +0.10, ≥2000: +0.07, ≥1990: +0.04, ≥1970: +0.02 |
| Penalización NaN | −0.05 | Si > 30% de las muestras son NaN |

Un pozo con las 7 familias, 20+ curvas, post-2010 y sin NaN alcanza DCS = 1.0.
Un pozo con solo GR tendrá DCS ≈ 0.54.

---

## 8. Flujo de cálculo

```
LAS files (well)
    │
    ├── Escanear curvas → familias, n_curves, año, profundidad
    │
    ├── Petrofísica:
    │   GR → Vsh → NTG, sellos
    │   RHOB (+ NPHI) → φ_total → φ_e
    │   φ_e + Sw_irr → k (Coates)
    │   RT + φ_e + Rw → Sw (Archie)
    │   CALI vs BIT → washout %
    │
    ├── Scoring:
    │   φ_e, k, h_net, depth → I_cap
    │   h_seal, n_barriers, seal_ratio, Vsh_seal → I_seal
    │   washout, year, CBL, n_families → I_well
    │   has_pressure, Sw, status → I_pres
    │   n_curves, families, year, nan_frac → DCS
    │
    └── Composición:
        WSI = DCS × (0.30·I_cap + 0.35·I_seal + 0.15·I_well + 0.20·I_pres)
        → Clasificación: Excelente / Bueno / Moderado / Pobre / No viable
```

---

## 9. Referencias

- Bachu, S. (2003). *Screening and ranking of sedimentary basins for
  sequestration of CO₂ in geological media in response to climate change*.
  Environmental Geology, 44(3), 277–289.
- IEAGHG (2009). *Development of Storage Coefficients for CO₂ Storage in
  Deep Saline Formations*. Technical Report 2009/13.
- Larionov, V.V. (1969). *Radiometry of Boreholes* (in Russian). Nedra, Moscow.
- Coates, G.R. & Denoo, S. (1981). *The Producibility Answer Product*.
  The Technical Review, 29(2), 55-63.
- Archie, G.E. (1942). *The electrical resistivity log as an aid in
  determining some reservoir characteristics*. Petroleum Transactions of
  AIME, 146, 54-62.

---

## 10. Limitaciones

1. **Sin datos de formación directos**: El scoring no tiene acceso a
   información geológica regional (fallas, continuidad del sello regional).
2. **Sin datos de integridad mecánica**: No se evalúan registros de
   cemento cuantitativamente (solo presencia/ausencia de CBL).
3. **Permeabilidad estimada**: k (Coates) es una aproximación empírica;
   la permeabilidad real puede diferir significativamente.
4. **Estado de presión**: Sin RFT/MDT, el estado de presión es "UNKNOWN"
   y recibe un score neutro.
5. **Coordenadas**: El WSI no incorpora ubicación geográfica; la
   evaluación espacial se hace en el reporte de todos los pozos.
