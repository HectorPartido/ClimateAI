"""ClimateAI: configuración compartida por todo el motor de IA.

Todas las rutas se calculan a partir de la raíz del repositorio, así el proyecto
corre igual en cualquier computadora después de clonarlo (nada de C:\\Users\\...).
Nadie debe escribir rutas absolutas: importen las constantes de este archivo.

    from src.config import DATA_RAW, DATA_PROCESSED, MODELS, SEMILLA
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---------------------------------------------------------------- hora
# Todas las fechas que ve el usuario van en hora de Cancún. Quintana Roo está en UTC-5 todo el año
# (sin horario de verano), así que basta un desfase fijo y no hace falta instalar tzdata en Windows.
ZONA_HORARIA = timezone(timedelta(hours=-5), "Cancún")
SUFIJO_HORA = "-0500"            # marca que se escribe en logs/entrenamiento.log junto a cada hora


def ahora() -> datetime:
    """Fecha y hora actuales en Cancún, sin importar la zona del servidor (Streamlit Cloud usa UTC)."""
    return datetime.now(ZONA_HORARIA)

# ---------------------------------------------------------------- rutas
RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROCESSED = RAIZ / "data" / "processed"
DATA_EXPERT = RAIZ / "data" / "expert"
MODELS = RAIZ / "models"
REPORTS = RAIZ / "reports"
FIGURAS = REPORTS / "figuras"
LOGS = RAIZ / "logs"

# ---------------------------------------------------------------- archivos de entrada (data/raw)
ARCH_TEMP = "GlobalLandTemperaturesByCountry.csv"
ARCH_GLOBAL = "GlobalTemperatures.csv"
ARCH_CO2 = "annual-co2-emissions-per-country.csv"

# ---------------------------------------------------------------- archivos que se generan
INDICADORES = DATA_PROCESSED / "indicadores_pais.csv"   # una fila por país con I1 a I6
PARTICION = DATA_PROCESSED / "particion.csv"            # pais, conjunto (Train o Test) y orden del split
NIVELES_EXPERTO = DATA_EXPERT / "niveles_experto.csv"   # niveles del docente (20 países de Test)
EXPERIMENTOS = REPORTS / "experimentos.csv"             # matriz de experimentación (Exp 1 a 5)
LOG_ENTRENAMIENTO = LOGS / "entrenamiento.log"

# Artefactos serializados (models/)
SCALER = MODELS / "scaler.joblib"
PCA_MODELO = MODELS / "pca.joblib"
KMEANS = MODELS / "kmeans_k4.joblib"        # modelo candidato (Exp 2)
GMM = MODELS / "gmm_k4.joblib"              # modelo comparativo (Exp 3)
DIFUSO = MODELS / "difuso.json"             # percentiles de Train y reglas de los 2 sistemas
GRUPOS = MODELS / "grupos.json"             # nombre, tamaño y centroide de cada grupo
RESUMEN = REPORTS / "resumen.json"          # números de la última ejecución (para el documento)

# Rango válido de cada entrada de predecir() (contrato de la sección 5 de la Entrega 2)
RANGOS = {"I1": (0.00, 0.60), "I2": (-1.00, 2.50), "I3": (0.00, 1.20),
          "I4": (0.0, 400.0), "I5": (0.00, 30.00), "I6": (-100.0, 500.0)}
SISTEMAS = ("adaptacion", "mitigacion")

# ---------------------------------------------------------------- decisiones de la Entrega 2 y calibración corregida (Exp 7)
# Nota de diagnóstico:
#   - Etapa 1 (agrupamiento): PCA (2 comp.) + K-means (k=4, Exp 2) supera las metas de silueta
#     (0.407 en Train >= 0.35; 0.382 en Test >= 0.30) y corrige la colinealidad de 6D (Exp 1: 0.318).
#   - Etapa 2 (difuso): las versiones originales (Exp 5 y Exp 6) fallaron la meta OE3 (>= 80 %)
#     en Mitigación (4/20 = 20 %, F1 = 0.23) y Adaptación (13/20 = 65 %, F1 = 0.62) porque:
#     (1) usaban percentiles equiponderados por país en I4/I5 (ley de potencias), inflando emisores
#         marginales (< 0.1 % mundial) como "medio"/"alto", y
#     (2) tenían reglas que promocionaban emisores marginales con I6 positivo o rompían monotonía.
#   - Solución (Exp 7): cuantiles ponderados por masa de emisiones solo sobre Train (w = x^p) y
#     reglas estrictamente monótonas sin tocar el conjunto Test ni las etiquetas del experto.
SEMILLA = 42
TEST_SIZE = 0.20                 # 160 países en Train y 41 en Test
ULTIMO_ANIO = 2012
K = 4
IND = ["I1", "I2", "I3", "I4", "I5", "I6"]
IND_LOG = ["I4", "I5"]           # se transforman con log10(x + 0.001) antes del z-score
NIVELES = ["Baja", "Media", "Alta", "Crítica"]
CORTES = (25, 50, 75)            # Baja < 25 <= Media < 50 <= Alta < 75 <= Crítica
UMBRAL_NO_CONCLUYENTE = 0.30     # fuerza máxima de las reglas por debajo de esto: "no concluyente"
META_CONCORDANCIA = 0.80         # OE3: al menos 16 de 20 países por sistema
META_SILUETA_TRAIN = 0.35        # OE2
META_SILUETA_TEST = 0.30
EXPONENTE_PESO_CAPACIDAD = 0.20  # peso x^0.20 para capacidad industrial histórica (I4 en Adaptación)
EXPONENTE_PESO_EMISIONES = 0.35  # peso x^0.35 para masa de emisiones (I4 e I5 en Mitigación)


def asegurar_carpetas() -> None:
    """Crea las carpetas de salida si no existen."""
    for carpeta in (DATA_PROCESSED, DATA_EXPERT, MODELS, REPORTS, FIGURAS, LOGS):
        carpeta.mkdir(parents=True, exist_ok=True)


def consola_utf8() -> None:
    """Evita errores con "°C" o "CO₂" en consolas de Windows que no usan UTF-8."""
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass