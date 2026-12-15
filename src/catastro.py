"""
Capa de concesiones mineras (catastro) para los mapas del proyecto.

Lee directamente el ZIP oficial ``CMI_WGS84.zip`` (shapefiles por zona UTM
17S/18S/19S), extrae los atributos mínimos para el popup y guarda una capa
compacta en JSON con coordenadas geográficas (lat/lon) listas para Folium.

Columnas usadas del DBF:
    CONCESION   nombre de la concesión
    D_ESTADO    estado legal
    SUSTANCIA   M (metálica) / N (no metálica)
    HASDATUM    superficie en hectáreas
    TIT_CONCES  titular
    CODIGOU     código del derecho minero
    DISTRI      distrito(s)
"""
from __future__ import annotations

import io
import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
from pyproj import Transformer

from . import config as cfg
from .utils import LOG

#: Categorías visuales para colorear los polígonos en el mapa.
COLORES_ESTADO = {
    "titulado": "#6a3d9a",
    "tramite": "#1b9e77",
    "cantera_planta": "#a6761d",
    "extinguido": "#777777",
}

#: Etiquetas legibles para el código de sustancia del catastro.
SUSTANCIAS = {"M": "Metálica", "N": "No metálica"}


def ruta_capa(alcance: str | None = None) -> Path:
    """Devuelve la ruta del JSON procesado del catastro para un alcance."""
    clave = (alcance or "moquegua").strip().lower()
    if clave == "peru":
        return cfg.ROOT / "data" / "processed" / "peru" / "catastro_minero.json"
    return cfg.ROOT / "data" / "processed" / "catastro_minero.json"


def categoria_estado(estado: str | None) -> str:
    """Agrupa ``D_ESTADO`` en una categoría visual estable."""
    texto = str(estado or "").lower()
    if "titulado" in texto or "acumulaci" in texto:
        return "titulado"
    if "trámite" in texto or "tramite" in texto:
        return "tramite"
    if any(k in texto for k in ("cantera", "planta", "relave")):
        return "cantera_planta"
    if any(k in texto for k in ("ext", "retiro", "cautelar")):
        return "extinguido"
    return "titulado"


def color_estado(estado: str | None) -> str:
    return COLORES_ESTADO.get(categoria_estado(estado), COLORES_ESTADO["titulado"])


def _decodificar(raw: bytes) -> str:
    raw = raw.strip()
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return raw.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    return raw.decode("latin1", errors="replace").strip()


def _leer_dbf(contenido: bytes) -> list[dict]:
    """Lector mínimo de DBF (dBase III/IV) sin dependencias externas."""
    nrec = struct.unpack("<I", contenido[4:8])[0]
    hlen = struct.unpack("<H", contenido[8:10])[0]
    rlen = struct.unpack("<H", contenido[10:12])[0]

    campos = []
    pos = 32
    while pos < len(contenido) and contenido[pos] != 0x0D:
        nombre = contenido[pos:pos + 11].split(b"\x00")[0].decode("latin1")
        tipo = chr(contenido[pos + 11])
        longitud = contenido[pos + 16]
        campos.append((nombre, tipo, longitud))
        pos += 32

    registros = []
    for i in range(nrec):
        inicio = hlen + i * rlen
        rec = contenido[inicio:inicio + rlen]
        if len(rec) < rlen:
            break
        p = 1
        fila = {}
        for nombre, _tipo, longitud in campos:
            fila[nombre] = _decodificar(rec[p:p + longitud])
            p += longitud
        registros.append(fila)
    return registros


def _leer_anillos_shp(contenido: bytes) -> list:
    """Lector mínimo de polígonos shapefile; devuelve una lista de anillos."""
    pos = 100
    salida = []
    while pos + 8 <= len(contenido):
        _num, longitud = struct.unpack(">ii", contenido[pos:pos + 8])
        pos += 8
        registro = contenido[pos:pos + longitud * 2]
        pos += longitud * 2
        if len(registro) < 44:
            salida.append(None)
            continue
        tipo = struct.unpack("<i", registro[:4])[0]
        if tipo not in (5, 15, 25):  # Polygon, PolygonZ, PolygonM
            salida.append(None)
            continue
        num_partes = struct.unpack("<i", registro[36:40])[0]
        num_puntos = struct.unpack("<i", registro[40:44])[0]
        p = 44
        partes = list(struct.unpack(
            f"<{num_partes}i", registro[p:p + 4 * num_partes]
        ))
        p += 4 * num_partes
        puntos = np.frombuffer(
            registro, dtype="<f8", count=2 * num_puntos, offset=p
        ).reshape(-1, 2)
        anillos = []
        for j, inicio in enumerate(partes):
            fin = partes[j + 1] if j + 1 < num_partes else num_puntos
            anillos.append(puntos[inicio:fin])
        salida.append(anillos)
    return salida


def _anillos_latlon(anillos, transformador: Transformer) -> list[list[list[float]]]:
    """Convierte anillos UTM a listas ``[lat, lon]`` redondeadas a 5 decimales."""
    resultado = []
    for anillo in anillos or []:
        if anillo is None or len(anillo) < 3:
            continue
        lon, lat = transformador.transform(anillo[:, 0], anillo[:, 1])
        puntos = [
            [round(float(la), 5), round(float(lo), 5)]
            for la, lo in zip(lat, lon)
            if np.isfinite(la) and np.isfinite(lo)
        ]
        # Quitar duplicados consecutivos y el punto de cierre (Leaflet cierra solo).
        limpio = []
        for punto in puntos:
            if not limpio or punto != limpio[-1]:
                limpio.append(punto)
        if len(limpio) > 1 and limpio[0] == limpio[-1]:
            limpio.pop()
        if len(limpio) >= 3:
            resultado.append(limpio)
    return resultado


def _iterar_shapefiles(ruta_zip: Path):
    """Itera ``(zona, nombre, dbf_bytes, shp_bytes)`` dentro del ZIP anidado."""
    with zipfile.ZipFile(ruta_zip) as externo:
        for nombre_externo in externo.namelist():
            if not nombre_externo.lower().endswith(".zip"):
                continue
            datos = externo.read(nombre_externo)
            with zipfile.ZipFile(io.BytesIO(datos)) as interno:
                componentes = {Path(n).suffix.lower(): interno.read(n)
                               for n in interno.namelist()}
            shp = componentes.get(".shp")
            dbf = componentes.get(".dbf")
            if shp is None or dbf is None:
                continue
            coincidencia = re.search(r"(\d{2})S", nombre_externo, re.IGNORECASE)
            if not coincidencia:
                coincidencia = re.search(r"(\d{2})S", " ".join(componentes), re.IGNORECASE)
            if not coincidencia:
                LOG.warning("No se pudo inferir la zona UTM de %s", nombre_externo)
                continue
            yield int(coincidencia.group(1)), nombre_externo, dbf, shp


def _parsear_hectareas(valor) -> float | None:
    try:
        x = float(str(valor).strip())
        return round(x, 4) if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def construir_capa(alcance: str = "moquegua", ruta_zip: Path | None = None) -> dict:
    """
    Construye la capa compacta del catastro para el alcance indicado.

    Moquegua usa solo la zona 19S y los polígonos cuyo campo ``DEPA`` menciona
    MOQUEGUA (incluye concesiones que cruzan límites regionales). Perú usa las
    zonas 17S, 18S y 19S completas.
    """
    clave = (alcance or "moquegua").strip().lower()
    ruta_zip = Path(ruta_zip) if ruta_zip is not None else cfg.CMI_ZIP
    if not ruta_zip.exists():
        raise FileNotFoundError(f"No existe el ZIP del catastro: {ruta_zip}")

    zonas_objetivo = {19} if clave != "peru" else {17, 18, 19}
    features: list[list] = []
    n_registros = 0
    n_omitidos = 0
    zonas_leidas = []
    archivos = []

    for zona, nombre_zip, dbf_bytes, shp_bytes in _iterar_shapefiles(ruta_zip):
        if zona not in zonas_objetivo:
            continue
        zonas_leidas.append(zona)
        archivos.append(nombre_zip)
        registros = _leer_dbf(dbf_bytes)
        geometrias = _leer_anillos_shp(shp_bytes)
        transformador = Transformer.from_crs(
            f"EPSG:327{zona:02d}", "EPSG:4326", always_xy=True
        )
        for fila, anillos in zip(registros, geometrias):
            if clave != "peru" and "MOQUEGUA" not in fila.get("DEPA", "").upper():
                continue
            n_registros += 1
            geom = _anillos_latlon(anillos, transformador)
            if not geom:
                n_omitidos += 1
                continue
            features.append([
                fila.get("CONCESION", ""),
                fila.get("D_ESTADO", ""),
                fila.get("SUSTANCIA", ""),
                _parsear_hectareas(fila.get("HASDATUM")),
                fila.get("TIT_CONCES", ""),
                fila.get("CODIGOU", ""),
                fila.get("DISTRI", ""),
                geom,
            ])

    meta = {
        "fuente": ruta_zip.name,
        "alcance": clave,
        "zonas_utm": sorted(set(zonas_leidas)),
        "archivos": archivos,
        "filtro": "DEPA contiene MOQUEGUA" if clave != "peru" else "Perú completo",
        "n_registros": n_registros,
        "n_features": len(features),
        "n_omitidos": n_omitidos,
        "sustancias": SUSTANCIAS,
        "colores_estado": COLORES_ESTADO,
        "crs_salida": "EPSG:4326",
    }
    LOG.info("Catastro %s: %d polígonos (%d omitidos por geometría)",
             clave, len(features), n_omitidos)
    return {"meta": meta, "features": features}


def guardar_capa(capa: dict, alcance: str | None = None) -> Path:
    ruta = ruta_capa(alcance if alcance is not None else capa.get("meta", {}).get("alcance"))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as fh:
        json.dump(capa, fh, ensure_ascii=False, separators=(",", ":"))
    LOG.info("Capa de catastro -> %s (%.2f MB)", ruta, ruta.stat().st_size / 1024 / 1024)
    return ruta


def cargar_capa(alcance: str | None = None, forzar: bool = False) -> dict | None:
    """
    Carga la capa procesada del alcance y, si no existe, la construye desde
    ``data/raw/CMI_WGS84.zip``. Devuelve ``None`` si no hay fuente disponible.
    """
    clave = (alcance or "moquegua").strip().lower()
    ruta = ruta_capa(clave)
    if ruta.exists() and not forzar:
        try:
            return json.loads(ruta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            LOG.warning("No se pudo leer la capa de catastro %s: %s", ruta, exc)
    if not cfg.CMI_ZIP.exists():
        LOG.warning("No hay capa de catastro en %s ni ZIP en %s", ruta, cfg.CMI_ZIP)
        return None
    try:
        capa = construir_capa(clave)
        guardar_capa(capa, clave)
        return capa
    except Exception as exc:
        LOG.warning("No se pudo construir la capa de catastro: %s", exc)
        return None
