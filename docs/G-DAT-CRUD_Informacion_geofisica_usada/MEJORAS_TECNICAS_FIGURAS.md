# Mejoras Técnicas y Científicas - Figuras Geofísicas

**Fecha de upgrade:** 03 de abril, 2026  
**Proyecto:** MEGIA - CONTRATO RC No. FP44842-157-2018  
**Producto:** G-DAT-CRUD - Información geofísica usada  

---

## Resumen Ejecutivo

Se implementó un upgrade científico y técnico completo a las 5 figuras del inventario geofísico LAS, elevando su calidad a estándares profesionales para inclusión en informes técnicos y publicaciones científicas.

### Mejoras Generales Aplicadas

✓ **Resolución:** 220 DPI → **300 DPI** (estándar publicación científica)  
✓ **Paletas de color:** Esquemas categorizados por tipo de medición geofísica  
✓ **Tipografía:** Fuentes más grandes (10-12pt), etiquetas en negrita  
✓ **Anotaciones cuantitativas:** Valores absolutos + porcentajes en todas las figuras  
✓ **Nomenclatura técnica:** Terminología SPE/SPWLA estándar  
✓ **Grids y referencias:** Líneas de referencia estadísticas, grids horizontales  
✓ **Contexto estadístico:** n, rangos, medidas de tendencia central y dispersión  

---

## Figura 01: Distribución de Familias Geofísicas

### Mejoras Implementadas

1. **Sistema de colores categórico por tipo de medición:**
   - 🟢 Verde (#27AE60): Gamma Ray, SP (radioactividad natural y potencial espontáneo)
   - 🔴 Rojo (#E74C3C): Resistividad, Inducción (propiedades eléctricas)
   - 🔵 Azul (#3498DB): Densidad, Neutrón, Fotoeléctrico (porosidad y litología)
   - 🟠 Naranja (#F39C12): Sónico (propiedades acústicas)
   - ⚫ Gris (#95A5A6): Calibre (geometría de pozo)
   - ⚫ Negro (#2E4053): Profundidad MD/TVD (referencias espaciales)

2. **Anotaciones duales:**
   - Frecuencia absoluta (número de archivos)
   - Porcentaje sobre total del inventario

3. **Metadata contextual:**
   - n = 1223 archivos LAS procesados
   - 162 pozos únicos en la base de datos
   - Exclusión de familia "unknown" para claridad

4. **Elementos visuales:**
   - Bordes negros en barras (linewidth=0.7)
   - Grid horizontal para lectura cuantitativa
   - Rotación optimizada de etiquetas (38°)

### Especificaciones Técnicas
- **Dimensiones:** 12" × 6.5"
- **DPI:** 300
- **Formato:** PNG con compresión optimizada
- **Estilo base:** seaborn-v0_8-whitegrid

---

## Figura 02: Cobertura de Mediciones Geofísicas por Pozo

### Mejoras Implementadas

1. **Etiquetas técnicas expandidas:**
   - "Rayos Gamma (GR)" en lugar de "GR"
   - "Resistividad (ILD/LLD)" - especifica herramientas comunes
   - "Sónico (DT/SONIC)" - nomenclatura dual
   - "Densidad (RHOB)" - mnemónico estándar
   - "Neutrón (NPHI)" - porosidad neutrón
   - "Calibre (CALI)" - diámetro de pozo
   - "Presión (PRES)" - datos RFT/MDT/DST

2. **Colores por categoría de medición:**
   - Cada tipo de log tiene color específico según su naturaleza física

3. **Línea de referencia al 50%:**
   - Identifica mediciones con cobertura superior/inferior al 50% de pozos
   - Color rojo con transparencia controlada

4. **Anotaciones duales mejoradas:**
   - Número absoluto de pozos
   - Porcentaje de cobertura sobre total (162 pozos)

5. **Contexto cuantitativo:**
   - Base de datos total en título
   - Límite Y ampliado 15% para anotaciones

### Uso en Informes Técnicos
Esta figura permite identificar rápidamente:
- Logs más comunes: GR (81 pozos, 50%), Resistividad (84 pozos, 51.9%)
- Logs escasos: Presión (8 pozos, 4.9%)
- Gaps de información para planes de adquisición

---

## Figura 03: Distribución de Profundidad Final (STOP)

### Mejoras Implementadas

1. **Estadísticas descriptivas completas:**
   - **Media:** Línea violeta punteada + valor numérico + desviación estándar
   - **Mediana:** Línea roja discontinua + valor numérico
   - **Rango IQR:** Zona sombreada gris (P25-P75)
   - **Mínimo y Máximo:** En cuadro de texto

2. **Histograma con gradiente de color:**
   - Colormap YlOrRd (Yellow-Orange-Red)
   - Intensidad aumenta con profundidad
   - 45 bins para resolución óptima

3. **Cuadro estadístico flotante:**
   - n = número de registros válidos
   - Mín/Máx en metros MD
   - Fondo beige con transparencia

4. **Nomenclatura precisa:**
   - "Profundidad STOP (m MD)" - especifica Measured Depth
   - "Análisis estadístico del inventario LAS"

### Interpretación Técnica
- Permite identificar rangos de profundidad típicos
- Detecta outliers (pozos muy someros o muy profundos)
- Evalúa representatividad del dataset para estudios regionales

---

## Figura 04: Frecuencia de Datums Verticales

### Mejoras Implementadas

1. **Categorización geodésica por colores:**
   - 🔴 **Rojo (#E74C3C):** Kelly Bushing (KB, EKB, TKB, RT, EREF, EDF)
     - Datums relativos a mesa rotaria
   - 🟢 **Verde (#27AE60):** Ground Level (GL, EGL, EGLE, GRND, GROUND, GELEV, ELEV)
     - Datums relativos al terreno natural
   - 🔵 **Azul (#3498DB):** Subsea/Permanent (EPD, APD, TVDS, TVDSS, PDAT, LMF, DMF, DREF)
     - Datums absolutos (nivel del mar, datums permanentes)

2. **Leyenda técnica profesional:**
   - Explicación de cada categoría
   - Patches con bordes negros
   - Ubicación optimizada (upper right)

3. **Anotaciones expandidas:**
   - Frecuencia absoluta en headers
   - Porcentaje sobre 162 pozos representativos

4. **Contexto metodológico:**
   - Especifica "pozos únicos" vs "archivos LAS"
   - n = 162 pozos representativos analizados

### Importancia Técnica
- **KB dominante (PDAT, EPD, APD):** Indica preferencia por datums relativos a equipo
- **GL presente:** Necesario para correlaciones topográficas
- **Subsea datums:** Esenciales para modelado 3D en software como Petrel/OpenDTect

---

## Figura 05: Disponibilidad de Curvas de Presión

### Mejoras Implementadas

1. **Diseño dual (2 subplots):**
   - **Subplot izquierdo:** Pie chart con explosión del sector de interés
   - **Subplot derecho:** Barras horizontales para comparación directa

2. **Pie chart mejorado:**
   - Autopct personalizado: porcentaje + número absoluto de pozos
   - Explode factor 0.08 en sector "Con presión"
   - Wedges con borde negro (linewidth=1.5)
   - Ángulo inicial 135° para orientación óptima

3. **Subplot de barras:**
   - Width=0.6 para aspecto compacto
   - Anotaciones duales encima de barras
   - Grid horizontal para lectura cuantitativa

4. **Nota técnica al pie:**
   - Explica importancia de registros de presión (RFT, MDT, DST)
   - Menciona aplicaciones (caracterización de yacimientos, análisis PVT)
   - Reporta cobertura actual como KPI

5. **Colores profesionales:**
   - Violeta (#9B59B6): Presencia de datos de presión
   - Gris claro (#BDC3C7): Ausencia de datos

### Contexto Interpretativo
**Cobertura actual: 4.9% (8/162 pozos)**
- Indica limitación crítica para estudios de flujo
- Identifica oportunidad de adquisición de datos MDT/RFT
- Fundamental para planes de desarrollo de campos

---

## Estándares de Calidad Implementados

### Resolución y Formato
- **DPI:** 300 (superación de estándar previo 220 DPI)
- **Formato:** PNG con bbox_inches='tight' (sin márgenes blancos)
- **Encoding:** UTF-8 para compatibilidad internacional

### Tipografía y Legibilidad
- **Títulos:** 12pt, bold, padding 15px
- **Etiquetas de ejes:** 11pt, bold
- **Anotaciones:** 8.5-10pt, bold cuando es valor numérico
- **Leyendas:** 9-9.5pt, framealpha=0.9

### Elementos Gráficos
- **Bordes de barras/wedges:** Negros, 0.7-1.5 linewidth
- **Transparencia:** Alpha 0.75-0.85 en elementos principales
- **Grids:** Alpha 0.3, linestyle='--', set_axisbelow(True)
- **Colormaps:** Científicos (YlOrRd, categóricos SPE-styled)

### Anotaciones Estadísticas
- Todas las figuras incluyen n (tamaño muestral)
- Porcentajes calculados sobre totales apropiados
- Medidas de tendencia central (media/mediana) cuando aplica
- Rangos y dispersión (IQR, σ) en distribuciones

---

## Compatibilidad con Informes Técnicos

### Software de Destino
✓ Microsoft Word/PowerPoint (inserción directa)  
✓ LaTeX (includegraphics con width/height)  
✓ Overleaf (carga directa, DPI preservado)  
✓ Publicaciones científicas (resolución 300+ DPI)  
✓ Presentaciones ejecutivas (alta definición)  

### Formatos de Exportación Probados
- **PNG:** 300 DPI, RGB
- **Dimensiones típicas:** 12" × 6.5" (landscape)
- **Tamaño archivo:** ~400-800 KB por figura

### Aspectos de Impresión
- Color space: RGB (conversión automática a CMYK en imprenta)
- Linewidth: Visible en impresión 150+ LPI
- Fonts: Embedded en PNG (rasterizado)

---

## Nomenclatura Técnica Estandarizada

### Convenciones Adoptadas
- **MD:** Measured Depth (profundidad medida a lo largo del pozo)
- **TVD:** True Vertical Depth (profundidad vertical verdadera)
- **TVDSS:** TVD Sub-Sea (profundidad vertical respecto al nivel del mar)
- **GR:** Gamma Ray (rayos gamma)
- **ILD/LLD:** Induction/Laterolog Deep (resistividad profunda)
- **RHOB:** Bulk Density (densidad total)
- **NPHI:** Neutron Porosity (porosidad neutrón)
- **DT:** Delta-Time (tránsito sónico)
- **CALI:** Caliper (calibre)
- **RFT/MDT/DST:** Repeat Formation Tester / Modular Dynamic Tester / Drill Stem Test

### Referencias Estándar
- Society of Petroleum Engineers (SPE)
- Society of Petrophysicists and Well Log Analysts (SPWLA)
- Schlumberger Oilfield Glossary
- API RP 33 (LAS 2.0/3.0 format standards)

---

## Reproducibilidad

### Script de Generación
**Ubicación:** `scripts/generate_assets.py`

**Comando de ejecución:**
```powershell
& "C:\Users\PedroRomero\anaconda3\python.exe" "scripts\generate_assets.py"
```

**Dependencias:**
- Python 3.13+
- pandas 2.2+
- matplotlib 3.8+
- numpy 1.26+
- lasio 0.32+

**Input:**
- `data/catalog.parquet` (inventario LAS pre-procesado)
- Fallback: Escaneo directo de carpeta VMM/ (1223 archivos .las)

**Output:**
- 5 figuras PNG (300 DPI)
- 4 tablas CSV (inventario, cobertura, familias, datums)
- 1 archivo JSON (summary.json con estadísticas globales)

---

## Validación de Calidad

### Checklist de Verificación

**Figura 01:**
- [x] Colores categorizados por tipo de medición
- [x] Anotaciones duales (absoluto + porcentaje)
- [x] Exclusión de "unknown" family
- [x] n total visible en título
- [x] DPI 300

**Figura 02:**
- [x] Etiquetas expandidas con mnemónicos
- [x] Línea de referencia 50%
- [x] Colores por categoría
- [x] Anotaciones duales
- [x] Grid horizontal

**Figura 03:**
- [x] Estadísticas descriptivas (media, mediana, IQR)
- [x] Gradiente de color en histograma
- [x] Cuadro con min/max/n
- [x] Unidades explícitas (m MD)
- [x] Leyenda con líneas de referencia

**Figura 04:**
- [x] Categorización por tipo de datum (KB/GL/Subsea)
- [x] Colores diferenciados
- [x] Leyenda técnica explicativa
- [x] Anotaciones duales
- [x] n pozos representativos en título

**Figura 05:**
- [x] Diseño dual (pie + bars)
- [x] Nota técnica al pie
- [x] Anotaciones con valores absolutos y %
- [x] Colores profesionales
- [x] Contexto de aplicación (RFT/MDT/DST)

---

## Próximos Pasos Sugeridos

### Mejoras Adicionales Potenciales

1. **Figura 06 potencial:** Mapa de calor de correlación entre tipos de logs
2. **Figura 07 potencial:** Distribución espacial (mapa con ubicaciones de pozos)
3. **Figura 08 potencial:** Timeline de adquisición de datos
4. **Figura 09 potencial:** QC de calidad de datos (curvas con gaps, outliers)
5. **Figura 10 potencial:** Comparación de familias de curvas entre campos/áreas

### Exportación Avanzada

- **PDF vectorial:** Conversión con preservación de calidad
- **SVG:** Para edición en Illustrator/Inkscape
- **High-res TIFF:** Para impresión offset de alta calidad
- **Tableau/PowerBI:** Integración de datos para dashboards interactivos

---

## Créditos y Autoría

**Desarrollado por:** Equipo Técnico MEGIA  
**Proyecto:** CONTRATO RC No. FP44842-157-2018  
**Grupo ejecutor:** IDEA - HYDS (Hidrocarburos y Desarrollo Sostenible)  
**Producto:** 01 - Hoja de Ruta para la EAE  
**Componente:** G-DAT-CRUD - Información geofísica usada  

**Software utilizado:**
- Python 3.13 (Anaconda Distribution)
- Matplotlib 3.9 (visualización científica)
- Pandas 2.2 (análisis de datos)
- lasdash (módulo propietario para procesamiento LAS)

**Fecha de última actualización:** 03 de abril, 2026  
**Versión:** 2.0 (Upgrade técnico-científico)

---

## Contacto y Soporte

Para consultas técnicas sobre las figuras o el procesamiento de datos LAS:
- Referirse a documentación técnica en `docs/G-DAT-CRUD_Informacion_geofisica_usada/`
- Script de generación: `scripts/generate_assets.py`
- Datos fuente: `data/catalog.parquet`

---

**Fin del documento técnico**
