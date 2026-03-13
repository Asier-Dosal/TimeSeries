# Análisis de Series Temporales: Fourier-SARIMAX vs Red Neuronal Wavelet

Comparación de dos enfoques para la predicción de series temporales climáticas: un modelo clásico **SARIMAX con regresión de Fourier** y una **Red Neuronal Wavelet (WNN)** con optimización de hiperparámetros mediante **Particle Swarm Optimization (PSO)**.

Se predicen la **temperatura media** y la **humedad relativa** diarias de Delhi utilizando el dataset público [Daily Climate Time Series Data](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data) de Kaggle.

<p align="center">
  <img src="results/01_series_originales.png" width="100%"/>
</p>

---

## Estructura del proyecto

```
├── timeseries.ipynb        # Cuaderno principal con todo el análisis
├── data/
│   ├── DailyDelhiClimateTrain.csv
│   └── DailyDelhiClimateTest.csv
├── results/                # Gráficas generadas automáticamente
└── README.md
```

---

## Metodología

### 1. Modelo SARIMAX-Fourier con variables exógenas (ARX)

Un SARIMAX clásico con estacionalidad $s = 365$ es computacionalmente intratable. En su lugar, se emplea una estrategia de **regresión de Fourier + componente autorregresivo con exógenas**:

$$y_t = \beta_0 + \beta_1 t + \sum_{k=1}^{K}\left[\alpha_k \sin\left(\frac{2\pi k t}{365.25}\right) + \gamma_k \cos\left(\frac{2\pi k t}{365.25}\right)\right] + \sum_{i=1}^{p} \phi_i \, r_{t-i} + \mathbf{x}_t^\top \boldsymbol{\theta} + \epsilon_t$$

- **Tendencia lineal** para capturar la evolución a largo plazo.
- **K armónicos de Fourier** para modelar la estacionalidad anual.
- **AR(p) sobre residuos** para la inercia a corto plazo.
- **Variables exógenas** (velocidad del viento, presión media) como información meteorológica adicional.
- Selección automática de $K$ y $p$ mediante **BIC**.
- Ajuste por **OLS en dos etapas**.

La descomposición de la señal en sus componentes de tendencia, estacionalidad y residuo:

<p align="center">
  <img src="results/03_descomposicion_fourier.png" width="100%"/>
</p>

Los parámetros óptimos seleccionados por BIC fueron **K=2 armónicos** para ambas variables, con **AR(4)** para temperatura y **AR(16)** para humedad, reflejando una mayor memoria temporal en la serie de humedad.

<p align="center">
  <img src="results/02_sarimax_walkforward_vs_multistep.png" width="100%"/>
</p>

### 2. Red Neuronal Wavelet (WNN) con PSO

Red neuronal con una capa oculta que utiliza la **wavelet de Morlet** como función de activación:

$$\psi(x) = \cos(5x) \cdot e^{-0.5x^2}$$

Características principales:

- **Dilataciones y traslaciones multi-escala** entrenables ($a_j$, $b_j$).
- Optimizador **Adam** con gradient clipping y mini-batch.
- **Early stopping** sobre conjunto de validación.
- Hiperparámetros (*lookback*, neuronas ocultas, *learning rate*, épocas) optimizados con **PSO de inercia adaptativa** (20 partículas × 25 iteraciones).

<p align="center">
  <img src="results/04_pso_convergencia.png" width="100%"/>
</p>

<p align="center">
  <img src="results/05_wnn_curvas_perdida.png" width="100%"/>
</p>

<p align="center">
  <img src="results/06_wnn_predicciones.png" width="100%"/>
</p>

### 3. Evaluación walk-forward

Ambos modelos se evalúan con **predicción walk-forward (one-step-ahead)**: en cada día del test se predice usando únicamente los valores reales disponibles hasta el día anterior, sin acumulación de errores. Esto refleja el caso de uso real: cada mañana se predice el clima de hoy con los datos de ayer.

---

## Resultados

### Tabla comparativa

| Variable    | Modelo                          | RMSE  | MAE   | MAPE (%) | R²     |
|:------------|:--------------------------------|:-----:|:-----:|:--------:|:------:|
| Temperatura | SARIMAX-Fourier (K=2, AR4+X)   | 1.61  | 1.28  | 6.52     | 0.9356 |
| Temperatura | WNN-PSO                         | 1.79  | 1.40  | 6.85     | 0.9203 |
| Humedad     | SARIMAX-Fourier (K=2, AR16+X)  | 6.74  | 5.22  | 10.46    | 0.8738 |
| Humedad     | WNN-PSO                         | 7.14  | 5.59  | 11.91    | 0.8585 |

<p align="center">
  <img src="results/09_barras_metricas.png" width="100%"/>
</p>

### Comparación visual de predicciones

<p align="center">
  <img src="results/07_comparacion_predicciones.png" width="100%"/>
</p>

<p align="center">
  <img src="results/08_panel_lado_a_lado.png" width="100%"/>
</p>

### Análisis de residuos y calidad del ajuste

<p align="center">
  <img src="results/10_analisis_residuos.png" width="100%"/>
</p>

<p align="center">
  <img src="results/11_scatter_real_vs_pred.png" width="100%"/>
</p>

<p align="center">
  <img src="results/12_error_acumulado.png" width="100%"/>
</p>

### Conclusiones

El modelo **SARIMAX-Fourier supera a la WNN** en ambas variables, con un R² de **0.936 vs 0.920** en temperatura y **0.874 vs 0.859** en humedad. Además, su tiempo de ejecución es significativamente menor al no requerir la búsqueda de hiperparámetros por PSO.

La humedad resulta más difícil de predecir para ambos modelos debido a su mayor variabilidad y ruido, como evidencia el análisis de residuos.

---

## Implementación desde cero

Tanto el modelo SARIMAX-Fourier como la WNN están **implementados desde cero con NumPy**, sin usar librerías de alto nivel como `statsmodels`, `pmdarima`, `tensorflow` o `pytorch`. Esto incluye:

- Ajuste por mínimos cuadrados ordinarios (OLS).
- Propagación hacia adelante y retropropagación manual con derivadas analíticas de la wavelet de Morlet.
- Optimizador Adam implementado manualmente.
- Algoritmo PSO completo con inercia adaptativa.

---

## Requisitos

```
numpy
pandas
matplotlib
scikit-learn
```

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

## Ejecución

```bash
jupyter notebook timeseries.ipynb
```

Ejecutar todas las celdas de forma secuencial. Las gráficas se guardan automáticamente en `results/`.

---

## Tecnologías

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?logo=matplotlib&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
