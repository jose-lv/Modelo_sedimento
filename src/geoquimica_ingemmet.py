"""
Fondo geoquímico regional a partir de sedimentos de quebrada del INGEMMET.

Consulta la capa ``Sedimentos de Quebrada`` del servicio REST público
``SERV_GEOQUIMICA_2022`` de GEOCATMIN y normaliza los resultados analíticos
a una tabla reproducible en mg/kg (ppm).

La capa es una recopilación de prospección geológico-minera (no monitoreo
ambiental OEFA). Se usa solo como referencia externa para construir un
escenario de fondo regional; nunca se incorpora como variable de los modelos
supervisados.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .utils import LOG, guardar_csv, guardar_json, leer_csv

#: Servicio REST oficial de GEOCATMIN (capa 0: Sedimentos de Quebrada).
URL_SERVICIO = (
    "https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/"
    "SERV_GEOQUIMICA_2022/MapServer"
)
URL_CONSULTA = f"{URL_SERVICIO}/0/query"
WHERE_MOQUEGUA = "REGION='Moquegua'"

#: Campo del servicio -> nombre canónico usado en el proyecto (mg/kg = ppm).
CAMPOS_METALES = {
    "AS_PPM": "Arsénico",
    "CD_PPM": "Cadmio",
    "CR_PPM": "Cromo",
    "CU_PPM": "Cobre",
    "HG_PPM": "Mercurio",
    "NI_PPM": "Níquel",
    "PB_PPM": "Plomo",
    "ZN_PPM": "Zinc",
}

CAMPOS_CONSULTA = [
    "CODIGO", "NOMBRE_PROYECTO", "ANO_DEL_P", "N_BOLETIN", "REGION",
    "CUENCA", "LATITUD", "LONGITUD", "URL_BOLETIN", *CAMPOS_METALES,
]

COLUMNAS_METADATA = [
    "CODIGO", "PROYECTO", "ANIO", "REGION", "CUENCA",
    "LATITUD", "LONGITUD", "N_BOLETIN", "URL_BOLETIN",
]


def ruta_fondo_moquegua() -> Path:
    """CSV procesado (versionado) con los sedimentos de quebrada de Moquegua."""
    # Ruta fija del alcance Moquegua: no debe cambiar al activar ``--alcance peru``.
    return cfg.ROOT / "data" / "processed" / "fondo_ingemmet_moquegua.csv"


def ruta_meta_moquegua() -> Path:
    """Metadatos de la consulta y del procesamiento de la capa regional."""
    return cfg.ROOT / "data" / "processed" / "fondo_ingemmet_moquegua_meta.json"


def ruta_raw_moquegua() -> Path:
    """Caché cruda de la respuesta ArcGIS REST (data/raw, ignorada por git)."""
    return cfg.DATA_RAW / "geocatmin_sedimentos_moquegua.json"


def _vacio() -> pd.DataFrame:
    columnas = list(COLUMNAS_METADATA)
    for metal in CAMPOS_METALES.values():
        columnas.extend([metal, f"censurado_{metal}"])
    return pd.DataFrame(columns=columnas)


def _factor_censura() -> float:
    """Factor de sustitución para valores '< LD' (coherente con el proyecto)."""
    return float(cfg.FACTORES_CENSURA.get(cfg.METODO_CENSURA, 0.5))


def parsear_valor(valor, factor_censura: float | None = None) -> tuple[float, bool]:
    """
    Convierte un valor del servicio a mg/kg y marca si es izquierdamente censurado.

    Acepta números y cadenas como ``'8'``, ``'0.05'``, ``'<0.01'``, ``'>15'``,
    ``'N.R.'`` o ``'N.R'``. Los valores ``< LD`` se sustituyen por ``LD * f``
    (por defecto ``LD/2``, el método principal del proyecto) y se marcan como
    censurados. Los no reportados devuelven ``NaN``.
    """
    factor = _factor_censura() if factor_censura is None else float(factor_censura)
    if valor is None:
        return np.nan, False
    if isinstance(valor, (int, float, np.integer, np.floating)):
        x = float(valor)
        return (x, False) if math.isfinite(x) else (np.nan, False)

    texto = str(valor).strip()
    if not texto:
        return np.nan, False
    compacto = texto.upper().replace(" ", "").replace(".", "")
    if compacto in {"NR", "NA", "N/A", "NODATA", "SIN DATO", "SINDATO"}:
        return np.nan, False

    texto = texto.replace(",", ".")
    izquierda = texto.startswith("<")
    derecha = texto.startswith(">")
    if izquierda or derecha:
        texto = texto[1:].strip()
    try:
        numero = float(texto)
    except ValueError:
        return np.nan, False
    if not math.isfinite(numero):
        return np.nan, False
    if izquierda:
        return numero * factor, True
    return numero, False


def _features_a_filas(features: list[dict]) -> list[dict]:
    filas = []
    for item in features or []:
        if not isinstance(item, dict):
            continue
        attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else item
        filas.append(attrs)
    return filas


def procesar_features(features: list[dict], factor_censura: float | None = None) -> pd.DataFrame:
    """Normaliza la respuesta ArcGIS a la tabla procesada del proyecto."""
    filas_atributos = _features_a_filas(features)
    if not filas_atributos:
        return _vacio()

    registro = []
    for attrs in filas_atributos:
        anio = pd.to_numeric(attrs.get("ANO_DEL_P"), errors="coerce")
        fila = {
            "CODIGO": str(attrs.get("CODIGO") or "").strip(),
            "PROYECTO": str(attrs.get("NOMBRE_PROYECTO") or "").strip(),
            "ANIO": int(anio) if pd.notna(anio) else np.nan,
            "REGION": str(attrs.get("REGION") or "").strip(),
            "CUENCA": str(attrs.get("CUENCA") or "").strip(),
            "LATITUD": pd.to_numeric(attrs.get("LATITUD"), errors="coerce"),
            "LONGITUD": pd.to_numeric(attrs.get("LONGITUD"), errors="coerce"),
            "N_BOLETIN": str(attrs.get("N_BOLETIN") or "").strip(),
            "URL_BOLETIN": str(attrs.get("URL_BOLETIN") or "").strip(),
        }
        for campo, metal in CAMPOS_METALES.items():
            valor, censurado = parsear_valor(attrs.get(campo), factor_censura)
            fila[metal] = valor
            fila[f"censurado_{metal}"] = bool(censurado)
        registro.append(fila)

    df = pd.DataFrame(registro, columns=[
        *COLUMNAS_METADATA,
        *[c for metal in CAMPOS_METALES.values()
          for c in (metal, f"censurado_{metal}")],
    ])
    if "CODIGO" in df.columns:
        df = df.loc[df["CODIGO"].astype(str).str.strip().ne("")]
        df = df.drop_duplicates(subset="CODIGO", keep="first")
    return df.reset_index(drop=True)


def consultar_servicio(
    where: str = WHERE_MOQUEGUA,
    url: str = URL_CONSULTA,
    timeout: int = 90,
) -> list[dict]:
    """Ejecuta la consulta REST sin geometría y devuelve la lista de features."""
    parametros = {
        "where": where,
        "outFields": ",".join(CAMPOS_CONSULTA),
        "returnGeometry": "false",
        "f": "json",
    }
    destino = f"{url}?{urllib.parse.urlencode(parametros)}"
    peticion = urllib.request.Request(
        destino,
        headers={"User-Agent": "ModeloSedimento/1.0 (tesis; consulta GEOCATMIN)"},
    )
    with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
        payload = json.loads(respuesta.read().decode("utf-8"))
    if "error" in payload:
        error = payload["error"]
        raise RuntimeError(
            f"GEOCATMIN respondió error {error.get('code')}: {error.get('message')}"
        )
    features = payload.get("features") or []
    if payload.get("exceededTransferLimit"):
        raise RuntimeError(
            "La consulta superó el límite de transferencia del servicio; "
            "filtrar por región o cuenca."
        )
    LOG.info("GEOCATMIN: %d sedimentos de quebrada descargados", len(features))
    return features


def construir_fondo_moquegua(forzar: bool = False) -> pd.DataFrame:
    """
    Descarga (o lee la caché cruda) y procesa los sedimentos de Moquegua.

    Guarda:
      - ``data/raw/geocatmin_sedimentos_moquegua.json`` (caché cruda)
      - ``data/processed/fondo_ingemmet_moquegua.csv`` (tabla normalizada)
      - ``data/processed/fondo_ingemmet_moquegua_meta.json`` (trazabilidad)
    """
    ruta_raw = ruta_raw_moquegua()
    consultado_en = None
    if ruta_raw.exists() and not forzar:
        try:
            crudo = json.loads(ruta_raw.read_text(encoding="utf-8"))
            features = crudo.get("features") or []
            consultado_en = crudo.get("consultado_en")
            LOG.info("GEOCATMIN: usando caché cruda %s", ruta_raw)
        except (OSError, json.JSONDecodeError) as exc:
            LOG.warning("No se pudo leer la caché cruda de GEOCATMIN: %s", exc)
            features = None
    else:
        features = None

    if features is None:
        features = consultar_servicio()
        consultado_en = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ruta_raw.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta_raw, "w", encoding="utf-8") as fh:
            json.dump({
                "consultado_en": consultado_en,
                "url": URL_CONSULTA,
                "where": WHERE_MOQUEGUA,
                "features": features,
            }, fh, ensure_ascii=False, separators=(",", ":"))

    df = procesar_features(features)
    guardar_csv(df, ruta_fondo_moquegua())

    meta = {
        "fuente": "INGEMMET - GEOCATMIN",
        "servicio": URL_SERVICIO,
        "capa": "Sedimentos de Quebrada (id 0)",
        "url_consulta": URL_CONSULTA,
        "where": WHERE_MOQUEGUA,
        "consultado_en": consultado_en,
        "n_registros": int(len(df)),
        "n_proyectos": int(df["PROYECTO"].nunique()) if "PROYECTO" in df else 0,
        "anios": sorted(int(x) for x in df["ANIO"].dropna().unique()) if "ANIO" in df else [],
        "regiones": sorted(df["REGION"].dropna().unique().tolist()) if "REGION" in df else [],
        "cuencas": sorted(df["CUENCA"].dropna().unique().tolist()) if "CUENCA" in df else [],
        "metales": list(CAMPOS_METALES.values()),
        "unidades": "mg/kg (ppm)",
        "metodo_censura": cfg.METODO_CENSURA,
        "factor_censura": _factor_censura(),
        "columnas_censuradas": [
            f"censurado_{m}" for m in CAMPOS_METALES.values()
        ],
        "advertencia": (
            "Datos de prospección geológico-minera del INGEMMET (no monitoreo "
            "ambiental OEFA). Referencia externa para el fondo regional; no "
            "se usan como variables de entrenamiento."
        ),
        "licencia_uso": "Información referencial y de consulta publicada por INGEMMET.",
        "distribucion_anios": {
            str(int(k)): int(v)
            for k, v in pd.to_numeric(df["ANIO"], errors="coerce")
            .value_counts(dropna=True).sort_index().items()
        } if "ANIO" in df else {},
    }
    guardar_json(meta, ruta_meta_moquegua())
    LOG.info("Fondo regional INGEMMET Moquegua: %d muestras -> %s",
             len(df), ruta_fondo_moquegua())
    return df


def cargar_fondo_moquegua(forzar: bool = False) -> pd.DataFrame:
    """
    Carga la tabla procesada de sedimentos de Moquegua.

    Si no existe (o ``forzar=True``), la construye desde la API o la caché
    cruda. Ante un fallo de red sin datos locales devuelve un DataFrame vacío
    para no impedir la generación del resto del pipeline.
    """
    ruta = ruta_fondo_moquegua()
    if ruta.exists() and not forzar:
        try:
            return leer_csv(ruta)
        except Exception as exc:
            LOG.warning("No se pudo leer %s: %s", ruta, exc)
    try:
        return construir_fondo_moquegua(forzar=forzar)
    except Exception as exc:
        LOG.warning(
            "No se pudo obtener la capa regional INGEMMET (%s); "
            "el fondo regional se omite.", exc,
        )
        return _vacio()
