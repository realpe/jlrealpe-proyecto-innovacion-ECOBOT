"""
===========================================================================
 Benchmark de inferencia por foto — portable RP3+ (NCNN/CPU) / Jetson (TensorRT/GPU)

 TRES MODOS:
   1) NORMAL  (por defecto): latencia en condiciones realistas. Disparo por
      temporizador (simula el sensor); la CPU descansa entre ciclos.
   2) ESTRÉS  (--estres): satura el equipo sin pausa y analiza si la latencia se
      DEGRADA con el tiempo (thermal throttling), comparando el primer tercio de
      la corrida contra el último, y registrando la temperatura PICO.
   3) BARRIDO (--barrido): corre la misma imagen a varias resoluciones
      (320/224/192) y arma una tabla latencia/FPS/CONFIANZA para ver el
      trade-off velocidad vs precisión.

 NOTA METODOLÓGICA: latencia limpia (modo normal) y estrés miden cosas distintas.
 La primera representa la operación real (depósitos espaciados); la segunda
 responde "¿aguanta el ritmo o se frena?". Preséntalas como pruebas separadas.

 Ejemplos:
   # Latencia limpia (lo ya hecho)
   python benchmark_temporizador.py --modelo yolo11n_ncnn_model --device cpu \
       --imgsz 320 --ciclos 20 --delay 3 --repeticiones 5 --imagen imagen.png

   # Estrés (delay corto, muchos ciclos)
   python benchmark_temporizador.py --modelo yolo11n_ncnn_model --device cpu \
       --estres --imgsz 320 --ciclos 200 --delay 1 --repeticiones 5 --imagen imagen.png

   # Barrido de resolución con confianza
   python benchmark_temporizador.py --modelo yolo11n_ncnn_model --device cpu \
       --barrido --repeticiones 30 --imagen imagen.png
===========================================================================
"""

import os
import sys
import time
import json
import argparse
import platform
import statistics
import subprocess
from datetime import datetime


def leer_temp_max():
    """Temperatura (°C) de la zona térmica más caliente, o None si no hay sensor."""
    temps = []
    try:
        base = "/sys/class/thermal"
        for zona in os.listdir(base):
            ruta = os.path.join(base, zona, "temp")
            if os.path.exists(ruta):
                with open(ruta) as f:
                    temps.append(int(f.read()) / 1000.0)
    except Exception:
        pass
    return round(max(temps), 1) if temps else None


def info_sistema():
    """Contexto de hardware/software para anexar al informe. Lo crítico es dejar
    registrado el power mode de la Jetson y la temperatura: sin eso los tiempos
    no son reproducibles ni comparables entre equipos."""
    datos = {
        "fecha_hora": datetime.now().isoformat(timespec="seconds"),
        "sistema": f"{platform.system()} {platform.release()}",
        "arquitectura": platform.machine(),
        "python": sys.version.split()[0],
    }
    es_jetson = os.path.exists("/etc/nv_tegra_release")
    datos["es_jetson"] = es_jetson

    try:
        import torch
        datos["torch"] = torch.__version__
        datos["cuda_disponible"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            datos["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        datos["torch"] = "no instalado"
        datos["cuda_disponible"] = False

    try:
        import ultralytics
        datos["ultralytics"] = ultralytics.__version__
    except Exception:
        datos["ultralytics"] = "no instalado"

    if es_jetson:
        try:
            salida = subprocess.check_output(
                ["nvpmodel", "-q"], stderr=subprocess.DEVNULL, text=True)
            datos["nvpmodel"] = salida.strip().replace("\n", " | ")
        except Exception:
            datos["nvpmodel"] = "no disponible"

    t = leer_temp_max()
    if t is not None:
        datos["temp_max_C"] = t
    return datos


def resumen(muestras):
    """Estadística de latencia en ms a partir de la lista de mediciones."""
    mo = sorted(muestras)
    n = len(mo)
    p95 = mo[min(int(0.95 * n), n - 1)]
    media = statistics.mean(muestras)
    return {
        "n_muestras": n,
        "media_ms": round(media, 2),
        "p50_ms": round(statistics.median(muestras), 2),
        "p95_ms": round(p95, 2),
        "min_ms": round(min(muestras), 2),
        "max_ms": round(max(muestras), 2),
        "desv_ms": round(statistics.pstdev(muestras), 2),
        "fps_media": round(1000.0 / media, 2),
    }


def abrir_camara(indice, ancho, alto):
    import cv2
    cam = cv2.VideoCapture(indice)
    if not cam.isOpened():
        return None
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cam


def capturar(cam, flush=5):
    """Vacía el buffer (descarta frames encolados) y devuelve el frame actual."""
    for _ in range(flush):
        cam.grab()
    ret, frame = cam.read()
    return frame if ret else None


def una_inferencia(modelo, fuente, imgsz, conf, device, nombres):
    """Ejecuta UNA inferencia cronometrando solo el modelo. Devuelve:
       (latencia_ms, confianza_top, clase_top). La confianza es la de la
       detección con mayor score; None si no hubo detecciones."""
    t0 = time.perf_counter()
    res = modelo(fuente, imgsz=imgsz, conf=conf, device=device, verbose=False)
    lat = (time.perf_counter() - t0) * 1000.0
    top_conf, top_clase = None, None
    try:
        boxes = res[0].boxes
        if boxes is not None and len(boxes) > 0:
            i = int(boxes.conf.argmax())          # caja de mayor confianza
            top_conf = round(float(boxes.conf[i]), 3)
            top_clase = nombres[int(boxes.cls[i])]
    except Exception:
        pass
    return lat, top_conf, top_clase


def analizar_tercios(latencias):
    """Compara el primer tercio vs el último para detectar degradación térmica.
    Un último tercio claramente más lento => thermal throttling."""
    n = len(latencias)
    if n < 6:
        return None
    t = n // 3
    prim = latencias[:t]
    ult = latencias[-t:]
    m_prim = statistics.mean(prim)
    m_ult = statistics.mean(ult)
    delta = m_ult - m_prim
    return {
        "media_primer_tercio_ms": round(m_prim, 2),
        "media_ultimo_tercio_ms": round(m_ult, 2),
        "degradacion_ms": round(delta, 2),
        "degradacion_pct": round(100.0 * delta / m_prim, 1),
    }


def resolver_fuente(args):
    """Decide la fuente de imagen. PRIORIDAD: --imagen sobre cámara. Si hay
    cámara y no se dio --imagen, captura UN frame y lo reutiliza (así la
    comparación es siempre sobre la misma imagen). Devuelve (fuente, cam)."""
    if args.imagen:
        if not os.path.exists(args.imagen):
            print(f"  [X] No existe la imagen indicada: {args.imagen}")
            return None, None
        print(f"  Fuente: imagen fija {args.imagen} (cámara NO usada)")
        return args.imagen, None
    cam = abrir_camara(args.camara, args.ancho, args.alto)
    if cam is None:
        print("  [X] No hay cámara y no se indicó --imagen. Aborto.")
        return None, None
    print(f"  Cámara abierta en /dev/video{args.camara}")
    frame = capturar(cam)
    if frame is None:
        print("  [X] No se pudo capturar el frame inicial.")
        cam.release()
        return None, None
    return frame, cam


# ==========================================================================
#  MODO BARRIDO — latencia/FPS/confianza por resolución
# ==========================================================================
def modo_barrido(modelo, fuente, args, sis):
    nombres = modelo.names
    resoluciones = [320, 224, 192]
    # Para EXPONER la confianza usamos un umbral bajo fijo: así la detección no
    # se filtra y siempre vemos su score real, independiente del umbral de
    # operación. La confianza depende de la imagen, así que es indicativa.
    conf_piso = 0.10

    print(f"\n  BARRIDO de resolución (conf piso={conf_piso}, "
          f"{args.repeticiones} inferencias por resolución)\n")
    tabla = []
    for imgsz in resoluciones:
        # Warmup por resolución: cambiar imgsz reconstruye buffers internos.
        for _ in range(5):
            una_inferencia(modelo, fuente, imgsz, conf_piso, args.device, nombres)
        lats, confs, clase = [], [], None
        for _ in range(args.repeticiones):
            lat, c, cl = una_inferencia(modelo, fuente, imgsz, conf_piso,
                                        args.device, nombres)
            lats.append(lat)
            if c is not None:
                confs.append(c)
                clase = cl
        r = resumen(lats)
        conf_media = round(statistics.mean(confs), 3) if confs else None
        fila = {
            "imgsz": imgsz,
            "media_ms": r["media_ms"],
            "p95_ms": r["p95_ms"],
            "fps_media": r["fps_media"],
            "clase_top": clase,
            "conf_media": conf_media,
        }
        tabla.append(fila)
        print(f"  imgsz={imgsz:>3}  |  {r['media_ms']:>7.2f} ms  |  "
              f"{r['fps_media']:>5.2f} FPS  |  conf={conf_media}  ({clase})")

    print("\n  TABLA COMPARATIVA (resolución vs velocidad vs confianza)")
    print("  " + "-" * 58)
    print(f"  {'imgsz':>6} | {'media_ms':>9} | {'p95_ms':>8} | {'FPS':>6} | "
          f"{'conf':>6} | clase")
    print("  " + "-" * 58)
    for f in tabla:
        print(f"  {f['imgsz']:>6} | {f['media_ms']:>9} | {f['p95_ms']:>8} | "
              f"{f['fps_media']:>6} | {str(f['conf_media']):>6} | {f['clase_top']}")
    print("  " + "-" * 58)
    print("  Nota: la confianza es indicativa (medida sobre una sola imagen).")

    registro = {
        "modo": "barrido",
        "config": vars(args),
        "sistema_inicio": sis,
        "sistema_fin": info_sistema(),
        "barrido": tabla,
    }
    with open(args.salida, "w") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    print(f"\n  Resultados guardados en: {args.salida}")


# ==========================================================================
#  MODO NORMAL / ESTRÉS — ciclos por temporizador
# ==========================================================================
def modo_ciclos(modelo, fuente, cam, args, sis):
    nombres = modelo.names
    kw_conf = args.conf

    # Warmup (no medido): la primera inferencia incluye carga e init de kernels.
    print(f"  Warmup: {args.warmup} inferencias (no medidas)...")
    for _ in range(args.warmup):
        una_inferencia(modelo, fuente, args.imgsz, kw_conf, args.device, nombres)

    etiqueta = "ESTRÉS" if args.estres else "NORMAL"
    print(f"  Modo {etiqueta}: {args.ciclos} ciclos, 1 disparo cada {args.delay}s, "
          f"{args.repeticiones} inferencias medidas por ciclo.\n")

    latencias = []
    confianzas = []
    detecciones_por_foto = []
    temp_pico = leer_temp_max()

    for c in range(1, args.ciclos + 1):
        time.sleep(args.delay)          # espera del "sensor": NO se cronometra
        if cam is not None:             # en modo cámara, refresca el frame
            f = capturar(cam)
            if f is not None:
                fuente = f
        n_det = 0
        for _ in range(args.repeticiones):
            lat, conf, cl = una_inferencia(modelo, fuente, args.imgsz,
                                           kw_conf, args.device, nombres)
            latencias.append(lat)
            if conf is not None:
                confianzas.append(conf)
                n_det = 1
        detecciones_por_foto.append(n_det)

        # Seguimiento de temperatura pico (clave en estrés).
        t_now = leer_temp_max()
        if t_now is not None and (temp_pico is None or t_now > temp_pico):
            temp_pico = t_now

        # En estrés, imprimir cada ciclo satura la consola; mostrar cada 10.
        if (not args.estres) or (c % 10 == 0) or (c == args.ciclos):
            print(f"  Ciclo {c:>4}/{args.ciclos}  |  det: {n_det}  |  "
                  f"últ. lat: {latencias[-1]:.1f} ms  |  temp: {t_now} °C")

    if cam is not None:
        cam.release()

    if not latencias:
        print("\n  [X] No se acumularon mediciones.")
        return

    r = resumen(latencias)
    sis_fin = info_sistema()
    temp_ini = sis.get("temp_max_C")
    temp_fin = sis_fin.get("temp_max_C")
    delta_temp = round(temp_fin - temp_ini, 1) if (temp_ini is not None and temp_fin is not None) else None

    print("\n" + "=" * 64)
    print(f"  RESULTADO ({etiqueta}) — latencia de inferencia (solo el modelo):")
    for k, v in r.items():
        print(f"    {k}: {v}")
    if confianzas:
        print(f"    conf_media: {round(statistics.mean(confianzas), 3)}")

    # Temperatura
    if temp_ini is not None:
        signo = "+" if (delta_temp or 0) >= 0 else ""
        print(f"\n  Temperatura: {temp_ini} °C (inicio) -> {temp_fin} °C (fin)  "
              f"| pico: {temp_pico} °C | incremento: {signo}{delta_temp} °C")

    # Análisis de degradación (estrella del modo estrés)
    tercios = analizar_tercios(latencias)
    if tercios and args.estres:
        print("\n  ANÁLISIS DE DEGRADACIÓN (primer tercio vs último):")
        print(f"    primer tercio: {tercios['media_primer_tercio_ms']} ms")
        print(f"    último tercio: {tercios['media_ultimo_tercio_ms']} ms")
        print(f"    degradación:   {tercios['degradacion_ms']} ms "
              f"({tercios['degradacion_pct']}%)")
        if tercios["degradacion_pct"] > 10:
            print("    [!] Degradación > 10%: posible thermal throttling.")
        else:
            print("    [OK] Latencia estable: sin throttling apreciable.")
    print("=" * 64)

    registro = {
        "modo": "estres" if args.estres else "normal",
        "config": vars(args),
        "sistema_inicio": sis,
        "sistema_fin": sis_fin,
        "temp_incremento_C": delta_temp,
        "temp_pico_C": temp_pico,
        "latencia_inferencia_ms": r,
        "conf_media": round(statistics.mean(confianzas), 3) if confianzas else None,
        "degradacion_tercios": tercios,
        "detecciones_por_foto": detecciones_por_foto,
    }
    with open(args.salida, "w") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    print(f"\n  Resultados guardados en: {args.salida}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark de inferencia por foto")
    parser.add_argument("--modelo", required=True,
                        help="Carpeta NCNN (RP3+) o archivo .engine (Jetson)")
    parser.add_argument("--device", default="cpu",
                        help="'cpu' para NCNN; '0' para GPU/TensorRT")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--ciclos", type=int, default=20)
    parser.add_argument("--delay", type=float, default=3.0,
                        help="Segundos entre disparos (simula el sensor)")
    parser.add_argument("--repeticiones", type=int, default=5,
                        help="Inferencias medidas por ciclo / por resolución")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--estres", action="store_true",
                        help="Modo estrés: analiza degradación por tercios + temp pico")
    parser.add_argument("--barrido", action="store_true",
                        help="Barrido imgsz 320/224/192 con tabla lat/FPS/confianza")
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--ancho", type=int, default=640)
    parser.add_argument("--alto", type=int, default=480)
    parser.add_argument("--imagen", default=None,
                        help="Imagen fija (tiene prioridad sobre la cámara)")
    parser.add_argument("--salida", default="benchmark_temporizador.json")
    args = parser.parse_args()

    if not os.path.exists(args.modelo):
        print(f"[X] No existe el modelo: {args.modelo}")
        return

    from ultralytics import YOLO

    print("=" * 64)
    print("  BENCHMARK DE INFERENCIA POR FOTO")
    print("=" * 64)
    sis = info_sistema()
    for k, v in sis.items():
        print(f"  {k}: {v}")
    print("-" * 64)

    print(f"  Cargando modelo: {args.modelo} (device={args.device})")
    modelo = YOLO(args.modelo, task="detect")

    fuente, cam = resolver_fuente(args)
    if fuente is None:
        return

    if args.barrido:
        if cam is not None:
            cam.release()          # el barrido reutiliza un solo frame fijo
            cam = None
        modo_barrido(modelo, fuente, args, sis)
    else:
        modo_ciclos(modelo, fuente, cam, args, sis)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrupción recibida. Saliendo...")
