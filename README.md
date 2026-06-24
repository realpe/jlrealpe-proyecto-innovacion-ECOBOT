# ECOBOT — Clasificación de residuos en el borde (Tercer Corte)

Proyecto de innovación · Maestría en IA Aplicada · **Universidad ICESI**
Facultad Barberi de Ingeniería, Diseño y Ciencias Aplicadas — Santiago de Cali, Valle del Cauca

**Autores:** Alejandra Forero Rodríguez · José Luis Realpe Muñoz · Santiago Aristizábal

---

## 1. ¿Qué es ECOBOT?

ECOBOT es una máquina de reciclaje que **clasifica residuos** (con foco en botellas PET) usando visión por computador en **hardware de borde** (*edge computing*). El modelo de detección es **YOLO11n**, entrenado para cinco clases: `Can`, `HDPE`, `PET_Bottle`, `Plastic_wrapper`, `Tetrapak`, sobre un dataset híbrido (Roboflow + fotografías propias).

Este repositorio contiene el trabajo del **tercer corte**, que aborda dos preguntas:

1. **¿Qué plataforma de cómputo conviene?** Comparación de rendimiento, con metodología idéntica, entre la plataforma actual (Raspberry Pi 3 B+) y una candidata de actualización (NVIDIA Jetson Orin Nano Super).
2. **¿Cómo debe operar y construirse la estación?** Definición de la arquitectura de *captura por evento* y propuesta de rediseño físico de la máquina.

---

## 2. Contexto: de dónde venimos

El **segundo corte** dejó dos conclusiones que enmarcan este trabajo:

- El software (entrenamiento + despliegue de YOLO11n) **funciona**: con una imagen nítida y el objeto completo, el modelo clasifica bien (confianzas de 0,78–0,88).
- El cuello de botella **no es el modelo, sino la adquisición de la imagen**: *motion blur* durante la caída del objeto y una geometría de captura que solo expone una fracción lateral del residuo.

El tercer corte ejecuta los compromisos derivados de ese hallazgo y agrega la dimensión de *plataforma de hardware*.

---

## 3. Hardware y software evaluados

| Característica        | Raspberry Pi 3 B+ (actual)                 | Jetson Orin Nano Super (candidata)        |
|----------------------|--------------------------------------------|-------------------------------------------|
| CPU                  | Cortex-A53 quad-core @ 1,4 GHz             | Cortex-A78AE 6-core @ 1,5 GHz             |
| GPU                  | — (sin GPU utilizable)                      | Ampere                                     |
| RAM                  | 1 GB                                        | 8 GB                                       |
| Refrigeración        | Disipador pasivo                            | Activa                                     |
| Sistema operativo    | Raspberry Pi OS Trixie (Debian 13) 64-bit  | JetPack 6.2.1 (L4T R36.4.4), Ubuntu 22.04 |
| Python               | 3.13.5                                      | 3.10.12                                    |
| PyTorch              | 2.12.1+cpu (sin CUDA)                       | 2.10.0 con CUDA 12.6                       |
| Ultralytics          | 8.4.73                                      | 8.4.75                                     |
| **Motor de inferencia** | **NCNN (CPU)**                           | **TensorRT 10.3.0 FP16 (GPU)**            |
| Modo de energía      | nominal (~5 W TDP)                          | 15 W y MAXN_SUPER (25 W)                   |

> Cada plataforma se evaluó en su **forma óptima de operación**, no con un formato común: la Pi 3 B+ (CPU-only) ejecuta el modelo en **NCNN**; la Jetson ejecuta el mismo modelo exportado a **TensorRT FP16** sobre la GPU. La exportación a TensorRT se hace en la propia Jetson (el `.engine` es específico del hardware) y tomó ~415 s, una sola vez.

Cámara común: webcam USB **Logitech C920**. Las mediciones de latencia se hicieron sobre una **imagen fija** (`benchmarks/imagen.png`, una botella PET) para aislar la inferencia del ruido de la cámara.

---

## 4. Metodología de benchmark

Un **único script** (`benchmarks/benchmark_temporizador.py`), ejecutable sin cambios en ambas plataformas, garantiza una metodología idéntica:

- El disparo de cada ciclo se simula con un **temporizador** (a falta de sensor físico).
- El temporizador y la captura quedan **fuera del cronómetro**: solo se mide la llamada al modelo.
- Se descartan **10 inferencias de *warmup*** (carga de pesos y construcción de *kernels* CUDA/TensorRT, no recurrentes en operación normal).
- Cada corrida acumula **100 mediciones** (20 ciclos × 5 inferencias) y reporta media, p50, p95, mín, máx, desviación y FPS, más temperatura y modo de energía, en un `.json` (ver `benchmarks/`).

Los comandos de instalación de dependencias y de exportación del modelo (NCNN y TensorRT) están en `benchmarks/comandos.txt`.

---

## 5. Resultados principales

| Plataforma / config.              | Lat. media (ms) | p95 (ms) | FPS   | Conf. | Temp. pico (°C) | Consumo (W)   |
|-----------------------------------|-----------------|----------|-------|-------|-----------------|---------------|
| RP3+ NCNN-CPU (normal)            | 364,3           | 385,0    | 2,74  | 0,894 | 45,1            | ~5 (nom.)     |
| RP3+ NCNN-CPU (estrés, 1000 inf.) | 367,7           | 381,9    | 2,72  | 0,894 | 47,2            | ~5 (nom.)     |
| Jetson 15 W TensorRT-GPU          | 28,6            | 29,2     | 34,97 | 0,866 | ~57             | ~6,6 (med.)   |
| Jetson MAXN_SUPER TensorRT-GPU    | 24,6            | 25,2     | 40,69 | 0,866 | ~57             | ~6,6 (med.)   |

> Pi: consumo nominal (TDP, no tiene sensor interno). Jetson: consumo **medido** con `tegrastats`.

### Hallazgos clave

- **La Jetson es ~15× más rápida** que la Pi 3 B+ (364,3 → 24,6 ms; 2,74 → 40,7 FPS) **consumiendo prácticamente lo mismo** (~6,6 W medidos vs ~5 W nominales). El único costo real de actualizar es el precio del equipo.
- **La Pi 3 B+ es estable**: bajo 1000 inferencias seguidas no hay *thermal throttling* (degradación −0,1 %, temp. pico 47,2 °C con disipador pasivo).
- **No se hizo prueba de estrés en la Jetson, a propósito**: `tegrastats` mostró uso de GPU < 20 % (mayoría en 0 %). Si el equipo no se acerca a la saturación, una prueba de estrés no mide nada. **La Jetson está sobredimensionada para YOLO11n**, y eso es en sí mismo un resultado.
- **Hallazgo sobre NCNN**: variar `imgsz` sobre un modelo NCNN de tamaño fijo (320) **no reduce la latencia** (224 resultó más lento que 320 por *padding*/reescalado interno). Para medir el *trade-off* resolución/velocidad habría que exportar un NCNN por cada resolución.
- **Overclock de la Pi 3 B+ a 1,45 GHz: descartado** (no arrancó estable; se revirtió sin daño). Como la prueba de estrés ya mostró que no está limitada por temperatura, no aportaba margen.

---

## 6. Los dos paradigmas de operación

El dimensionamiento del equipo **depende de cómo se opere la estación**:

- **Paradigma A — Captura disparada por sensor.** El conteo lo hace un sensor; la inferencia ocurre sobre una foto fija, sin urgencia. La latencia **no es crítica** → la Pi 3 B+ basta (justa).
- **Paradigma B — Inferencia en vivo (video).** El conteo se hace por línea de cruce en video continuo. Exige FPS suficientes (regla práctica: ver el objeto en ≥ 3 fotogramas, `T ≥ 3/R`). A 2,74 FPS la Pi 3 B+ **es insuficiente**; la Jetson (40,7 FPS) se justifica.

> En **ambos** paradigmas la captura debe resolverse primero (objeto nítido, completo y a velocidad manejable). El equipo potente es condición **necesaria, no suficiente**. La inferencia durante la caída libre no es viable con ningún equipo por el *motion blur*.

---

## 7. Arquitectura propuesta: captura por evento

Desacopla dos problemas con exigencias opuestas:

- **Conteo** → barato, determinista, en tiempo real → lo resuelve un **sensor** (fuente de verdad). Cada depósito suma uno, sin depender del modelo ni de la luz.
- **Clasificación** → costosa y falible, pero diferible → la resuelve **cámara + YOLO** sobre una foto fija, en modo *best-effort*.

Al desacoplar, la latencia del equipo **deja de bloquear el conteo**. Cuando la confianza cae bajo el umbral, el registro se marca como `baja_confianza` y su imagen alimenta el reentrenamiento.

---

## 8. Rediseño físico propuesto de la estación

- **Reposicionar la cámara** (encuadre frontal, objeto completo) con **iluminación difusa y constante** → mejora mAP y reduce baja confianza.
- **Tobogán más largo e inclinado** (ángulo α a calibrar) → el objeto se desliza más lento → ventana de captura más amplia.
- **Doble sensor**: `Sensor 1` activa cámara + luces al detectar entrada; `Sensor 2` registra el conteo. Esto evita mantener cámara e iluminación siempre encendidas.
- **Captura por demanda** → menor consumo → **operación con baterías viable**.

---

## 9. Conclusiones y próximos pasos

**Conclusión de dimensionamiento:** para captura disparada (Paradigma A), la Pi 3 B+ cumple y una **Raspberry Pi 4/5** sería una mejora opcional (a validar); la Jetson sería injustificada. Para inferencia en vivo (Paradigma B), la Pi 3 B+ no alcanza y la Jetson se justifica.

**Próximos pasos comprometidos:**

1. Rediseñar físicamente la estación (cámara, iluminación, tobogán, doble sensor).
2. Medir una **Raspberry Pi 4/5** con la misma metodología (convertir la recomendación en dato).
3. Cuantificar la confusión entre clases plásticas (PET vs HDPE) con **matriz de confusión** y ampliar el dataset con poses/encuadres representativos.
4. Implementar el **registro de eventos** de depósito (clase, *timestamp*, confianza, miniatura, estado).
5. Calibrar el ángulo del tobogán y el retardo de captura.

---

## 10. Estructura del repositorio

```
jlrealpe-proyecto-innovacion-ECOBOT/
├── README.md
├── .gitignore                          
├── benchmarks/
│   ├── benchmark_temporizador.py       # Script único de medición (Pi y Jetson)
│   ├── comandos.txt                    # Comandos de instalación / exportación usados
│   ├── imagen.png                      # Imagen de prueba (botella PET) para las inferencias
│   ├── rp3_normal.json                 # Pi 3 B+ NCNN-CPU (base)
│   ├── rp3_ncnn_cpu.json               # Pi 3 B+ NCNN-CPU (base)
│   ├── rp3_estres.json                 # Pi 3 B+ — estrés 1000 inf.
│   ├── rp3_barrido.json                # Barrido de resolución (imgsz)
│   └── jetson_tensorrt.json            # Jetson MAXN_SUPER (TensorRT FP16)
├── informe/
│   ├── informe_tercer_corte.pdf        # Informe final (IEEE, 2 columnas) — salida canónica
│   ├── informe_tercer_corte.tex        # Fuente LaTeX
│   └── fig/                            # Figuras para compilar el latex
└── modelos/
    ├── best.pt                         # Pesos entrenados (PyTorch)
    └── best.onnx                       # Exportación ONNX (intermedia)
```

## 11. Cómo reproducir el informe (LaTeX → PDF)

Requiere una distribución TeX (TeX Live / MiKTeX) con `mathptmx`, `titlesec`, `booktabs`, `xcolor`, `caption`, `subcaption`, `geometry`, `enumitem`, `stfloats`.

```bash
cd informe
pdflatex informe_tercer_corte.tex
pdflatex informe_tercer_corte.tex   # 2.ª pasada: resuelve referencias cruzadas
```

---

## 12. Licencia y uso

Trabajo académico de la Maestría en IA Aplicada (Universidad ICESI). Define la licencia según las normas de tu programa antes de hacer el repo público (por ejemplo, MIT para el código y derechos reservados para el documento, o privado mientras se evalúa).
