"""
Mapa de focos críticos, ranking de puntos, exportación de resultados
(RF-16 y RF-18) y verificación del checklist de aceptación del MVP.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import catastro
from . import config as cfg
from . import geoquimica_ingemmet
from . import indices
from .utils import LOG, guardar_csv, guardar_json


# --------------------------------------------------------------------------
# Paletas y escalas del mapa
# --------------------------------------------------------------------------
#: Colores del nivel de riesgo normativo (coherentes con plots.mapa_nivel).
COLORES_NIVEL = {
    "Bajo": "#2c7bb6",
    "Medio": "#ffffbf",
    "Alto": "#fdae61",
    "Muy alto": "#d7191c",
    "Sin dato": "#bdbdbd",
}

#: Paleta de clusters deliberadamente distinta de la escala de riesgo: un
#: cluster describe una firma química, no un nivel de peligro.
PALETA_CLUSTER = [
    "#1b9e77", "#7570b3", "#e7298a", "#66a61e",
    "#a6761d", "#666666", "#8c510a", "#01665e",
]

#: Escala secuencial para el PLI (observado y predicho). Los cortes coinciden
#: con los usados en el informe para que ambas vistas sean comparables.
BINS_PLI = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, np.inf]
COLORES_PLI = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#e31a1c"]
ETIQUETAS_PLI = ["< 1", "1 – 2", "2 – 3", "3 – 5", "5 – 10", "≥ 10"]

#: Cambio de PLI al usar el fondo regional INGEMMET en lugar del P25 local.
#: Valores negativos indican que el PLI baja con el fondo regional.
BINS_DELTA_PLI = [-999.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, np.inf]
COLORES_DELTA_PLI = [
    "#08519c", "#6baed6", "#c6dbef", "#f7f7f7",
    "#fee0b6", "#fd8d3c", "#b2182b",
]
ETIQUETAS_DELTA_PLI = [
    "≤ −2", "−2 a −1", "−1 a −0.5", "−0.5 a 0",
    "0 a 0.5", "0.5 a 1", "≥ 1",
]

#: Probabilidad del clasificador de exceder al menos un PEL.
BINS_PROB = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
COLORES_PROB = ["#f2f0f7", "#cbc9e2", "#9e9ac8", "#6a51a3", "#3f007d"]
ETIQUETAS_PROB = ["0 – 0,2", "0,2 – 0,4", "0,4 – 0,6", "0,6 – 0,8", "0,8 – 1,0"]

COLORES_CLASE = {0.0: "#4d9221", 1.0: "#b2182b"}
ETIQUETAS_CLASE = {0.0: "No excede ≥1 PEL", 1.0: "Excede ≥1 PEL"}

#: Nombres en español del perfil de clusters → símbolo químico.
SIMBOLOS_METALES = {
    "Aluminio": "Al", "Antimonio": "Sb", "Arsénico": "As", "Azufre Total": "S",
    "Bario": "Ba", "Berilio": "Be", "Bismuto": "Bi", "Boro": "B",
    "Cadmio": "Cd", "Calcio": "Ca", "Cerio": "Ce", "Cobalto": "Co",
    "Cobre": "Cu", "Cromo": "Cr", "Cromo Hexavalente": "Cr(VI)",
    "Estaño": "Sn", "Estroncio": "Sr", "Fósforo": "P", "Hierro": "Fe",
    "Litio": "Li", "Magnesio": "Mg", "Manganeso": "Mn", "Mercurio": "Hg",
    "Molibdeno": "Mo", "Níquel": "Ni", "Plata": "Ag", "Plomo": "Pb",
    "Potasio": "K", "Selenio": "Se", "Silicio": "Si", "Sodio": "Na",
    "Talio": "Tl", "Titanio": "Ti", "Torio": "Th", "Uranio": "U",
    "Vanadio": "V", "Wolframio": "W", "Zinc": "Zn",
}

#: Modos de color del mapa. El identificador es también el nombre de la capa.
MODOS_COLOR = {
    "nivel_riesgo": "Riesgo observado (CCME)",
    "PLI": "PLI observado",
    "PLI_ingemmet": "PLI con fondo INGEMMET (sensibilidad)",
    "delta_PLI_ingemmet": "Cambio de PLI: INGEMMET − P25 local",
    "cluster_kmeans": "Cluster K-Means",
    "cluster_gmm": "Cluster GMM",
    "PLI_predicho_mapa": "PLI predicho (OOF)",
    "prob_riesgo_alto_mapa": "Prob. exceder PEL (predicha)",
    "clase_predicha_mapa": "Clase predicha (excede PEL)",
}


# --------------------------------------------------------------------------
# Coordenadas
# --------------------------------------------------------------------------
def utm_a_latlon(este, norte, zona: int = 19):
    """Convierte UTM (sur) a latitud/longitud usando pyproj."""
    from pyproj import Transformer
    tr = Transformer.from_crs(f"EPSG:327{zona:02d}", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(np.asarray(este, dtype=float), np.asarray(norte, dtype=float))
    return lat, lon


def _coords_latlon(d: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte coordenadas UTM a lat/lon **por fila**, usando la zona de cada
    muestra. En el Perú conviven las zonas 17S, 18S y 19S; usar una sola zona
    modal desplazaría cientos de kilómetros los puntos de las otras zonas.
    """
    d = d.copy()
    zonas = pd.to_numeric(d.get("TXZONA"), errors="coerce")
    if not isinstance(zonas, pd.Series):
        zonas = pd.Series(19, index=d.index, dtype=float)
    zonas = zonas.fillna(19)
    d["lat"] = np.nan
    d["lon"] = np.nan
    for z in sorted(zonas.unique()):
        mascara = zonas.eq(z)
        if not mascara.any():
            continue
        try:
            lat, lon = utm_a_latlon(
                d.loc[mascara, "COORD_ESTE"], d.loc[mascara, "COORD_NORTE"],
                zona=int(z),
            )
        except Exception as exc:  # zona inválida o coordenada no numérica
            LOG.warning("No se pudieron proyectar %d filas en zona %s: %s",
                        int(mascara.sum()), z, exc)
            continue
        d.loc[mascara, "lat"] = np.asarray(lat, dtype=float)
        d.loc[mascara, "lon"] = np.asarray(lon, dtype=float)
    return d


# --------------------------------------------------------------------------
# Ranking de puntos críticos
# --------------------------------------------------------------------------
def ranking_puntos(riesgo: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Agrega por punto de muestreo y ordena por severidad normativa y PLI."""
    cols = ["PUNTO_NORMALIZADO", "DISTRITO", "PLI", "RI", "nivel_pli",
            "nivel_riesgo", "nivel_riesgo_num", "n_metales_sobre_pel",
            "metal_dominante_normativo", "metal_dominante", "excede_pel",
            "COORD_ESTE", "COORD_NORTE", "ANIO"]
    cols = [c for c in cols if c in riesgo.columns]
    d = riesgo[cols].dropna(subset=["PLI"])

    g = d.groupby("PUNTO_NORMALIZADO").agg(
        n_muestras=("PLI", "size"),
        PLI_mediano=("PLI", "median"),
        PLI_max=("PLI", "max"),
        RI_mediano=("RI", "median"),
        distrito=("DISTRITO", "first"),
        metal_dominante_normativo=("metal_dominante_normativo",
                                   lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan),
        metal_enriquecido_cf=("metal_dominante",
                              lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan),
        pct_excede_pel=("excede_pel", "mean"),
        max_metales_sobre_pel=("n_metales_sobre_pel", "max"),
        nivel_riesgo_num=("nivel_riesgo_num", "max"),
        este=("COORD_ESTE", "first"),
        norte=("COORD_NORTE", "first"),
        anio_min=("ANIO", "min"),
        anio_max=("ANIO", "max"),
    ).reset_index()
    g["pct_excede_pel"] = (100 * g["pct_excede_pel"]).round(1)
    g["nivel"] = g["nivel_riesgo_num"].map({0: "Bajo", 1: "Medio", 2: "Alto", 3: "Muy alto"})
    g["nivel_pli"] = pd.cut(
        g["PLI_mediano"], bins=[-np.inf, 1, 2, 3, np.inf],
        labels=["Bajo", "Medio", "Alto", "Muy alto"],
    )
    g = g.sort_values(["nivel_riesgo_num", "PLI_mediano"], ascending=[False, False])
    return g.head(top).reset_index(drop=True)


def ranking_con_shap(ranking: pd.DataFrame, contribucion: pd.DataFrame) -> pd.DataFrame:
    """Añade la variable que más aporta según SHAP en las muestras del punto."""
    if contribucion is None or contribucion.empty or cfg.COLUMNA_GRUPO not in contribucion:
        return ranking
    por_punto = (
        contribucion.groupby(cfg.COLUMNA_GRUPO)["variable_mas_influyente"]
        .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan)
        .rename("variable_shap_dominante")
    )
    return ranking.merge(
        por_punto, left_on="PUNTO_NORMALIZADO", right_index=True, how="left"
    )


def zonas_criticas(riesgo: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """
    Agrega las muestras por celda de 5 × 5 km y ordena las zonas por severidad
    normativa. Responde al objetivo del plan de localizar zonas críticas, no
    solo puntos aislados.
    """
    if "GRID_5KM" not in riesgo.columns:
        return pd.DataFrame()
    cols = ["GRID_5KM", "PUNTO_NORMALIZADO", "DISTRITO", "PLI", "RI",
            "nivel_riesgo", "nivel_riesgo_num", "n_metales_sobre_pel",
            "metal_dominante", "metal_dominante_normativo",
            "COORD_ESTE", "COORD_NORTE", "ANIO"]
    d = riesgo[[c for c in cols if c in riesgo.columns]].dropna(subset=["GRID_5KM"])
    if d.empty:
        return pd.DataFrame()

    g = d.groupby("GRID_5KM").agg(
        n_muestras=("PLI", "size"),
        n_puntos=("PUNTO_NORMALIZADO", "nunique"),
        PLI_mediano=("PLI", "median"),
        PLI_max=("PLI", "max"),
        max_metales_sobre_pel=("n_metales_sobre_pel", "max"),
        nivel_riesgo_num=("nivel_riesgo_num", "max"),
        pct_alto=("nivel_riesgo", lambda s: 100 * s.isin(["Alto", "Muy alto"]).mean()),
        distrito=("DISTRITO", lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan),
        metal_dominante_normativo=("metal_dominante_normativo",
                                   lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan),
        este=("COORD_ESTE", "median"),
        norte=("COORD_NORTE", "median"),
        anio_min=("ANIO", "min"),
        anio_max=("ANIO", "max"),
    ).reset_index()

    g["nivel_riesgo"] = g["nivel_riesgo_num"].map(
        {0: "Bajo", 1: "Medio", 2: "Alto", 3: "Muy alto"}
    )
    g["pct_alto"] = g["pct_alto"].round(1)

    # Límite inferior del IC 95 % de Wilson para la proporción de muestras en
    # Alto/Muy alto. Evita que una celda con una sola muestra al 100 % desplace
    # a una zona con decenas de puntos y 95 % de excedencia.
    z = 1.96
    p = g["pct_alto"] / 100.0
    n = g["n_muestras"].astype(float)
    denom = 1.0 + z * z / n
    centro = (p + z * z / (2.0 * n)) / denom
    margen = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    g["pct_alto_ic95_inf"] = (100.0 * (centro - margen)).clip(lower=0).round(1)

    g = g.sort_values(
        ["nivel_riesgo_num", "pct_alto_ic95_inf", "n_puntos", "PLI_mediano"],
        ascending=False,
    )
    if top is not None:
        g = g.head(top)
    return g.reset_index(drop=True)


# --------------------------------------------------------------------------
# Utilidades del mapa
# --------------------------------------------------------------------------
def _leer_csv(ruta) -> pd.DataFrame | None:
    ruta = Path(ruta)
    if not ruta.exists():
        return None
    try:
        return pd.read_csv(ruta, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError) as exc:
        LOG.warning("No se pudo leer %s: %s", ruta, exc)
        return None


def _es_verdadero(valor) -> bool:
    if pd.isna(valor):
        return False
    if isinstance(valor, str):
        return valor.strip().lower() in {"true", "1", "sí", "si", "yes"}
    return bool(valor)


def _fmt(valor, dec: int = 2, sufijo: str = "") -> str:
    try:
        if pd.isna(valor):
            return "s/d"
        return f"{float(valor):.{dec}f}{sufijo}"
    except (TypeError, ValueError):
        return "s/d"


def _simbolos_elementos(texto) -> str:
    """Convierte 'Antimonio, Plomo, Arsénico' en 'Sb–Pb–As'."""
    if not isinstance(texto, str) or not texto.strip():
        return ""
    partes = [p.strip() for p in texto.split(",") if p.strip()]
    return "–".join(SIMBOLOS_METALES.get(p, p) for p in partes)


def _etiquetas_clusters(perfil: pd.DataFrame | None) -> dict[int, str]:
    if perfil is None or perfil.empty or "cluster" not in perfil.columns:
        return {}
    etiquetas = {}
    for _, r in perfil.iterrows():
        try:
            c = int(r["cluster"])
        except (TypeError, ValueError):
            continue
        simbolos = _simbolos_elementos(r.get("elementos_dominantes"))
        etiquetas[c] = f"C{c} · {simbolos}" if simbolos else f"C{c}"
    return etiquetas


def _cargar_perfil_clusters() -> pd.DataFrame | None:
    return _leer_csv(cfg.TABLES / "perfil_clusters.csv")


def cargar_capa_catastro(alcance: str | None = None) -> dict | None:
    """Carga la capa de concesiones mineras del alcance (o ``None``)."""
    try:
        return catastro.cargar_capa(alcance or cfg.ALCANCE)
    except Exception as exc:  # no impedir que se genere el mapa de focos
        LOG.warning("No se pudo cargar la capa de concesiones mineras: %s", exc)
        return None


def _unir_por_id(base: pd.DataFrame, extra: pd.DataFrame | None,
                 columnas: list[str]) -> pd.DataFrame:
    """Une por ``id_muestra`` y, si no existe, por posición (compatibilidad)."""
    if extra is None or getattr(extra, "empty", True):
        return base
    cols = [c for c in columnas if c in extra.columns and c not in base.columns]
    if not cols:
        return base
    extra = extra.copy()
    if "id_muestra" in base.columns and "id_muestra" in extra.columns:
        extra = extra.drop_duplicates("id_muestra").set_index("id_muestra")
        return base.join(extra[cols], on="id_muestra")
    extra = extra.reset_index(drop=True)
    if len(extra) != len(base):
        LOG.warning("Sin id_muestra y longitud distinta: no se unen %s", cols)
        return base
    extra.index = base.index
    return base.join(extra[cols], how="left")


def _predicciones_finales(predicciones=None) -> pd.DataFrame:
    """Reúne las predicciones del modelo final (in-sample) por ``id_muestra``."""
    if isinstance(predicciones, dict):
        marcos = [v for v in predicciones.values() if isinstance(v, pd.DataFrame)]
    elif isinstance(predicciones, pd.DataFrame):
        marcos = [predicciones]
    else:
        marcos = []
        for nombre in ("regresion_pli", "clasificacion_riesgo"):
            f = _leer_csv(cfg.DATA_PROCESSED / f"predicciones_{nombre}.csv")
            if f is not None:
                marcos.append(f)
    if not marcos:
        return pd.DataFrame()

    out = None
    for f in marcos:
        if "id_muestra" not in f.columns:
            continue
        cols = ["id_muestra"] + [
            c for c in ("PLI_predicho", "prob_riesgo_alto", "clase_predicha")
            if c in f.columns
        ]
        f = f[cols].drop_duplicates("id_muestra")
        out = f if out is None else out.merge(f, on="id_muestra", how="outer")
    return out if out is not None else pd.DataFrame()


def _predicciones_mapa(predicciones=None) -> pd.DataFrame:
    """
    Combina predicciones OOF (honestas) con las del modelo final.

    Para las muestras con OOF se usa la predicción fuera de fold; si el
    archivo OOF no existe o no se puede emparejar, se usa la del modelo final
    y se marca explícitamente en ``fuente_pli`` / ``fuente_prob``.
    """
    final = _predicciones_finales(predicciones)
    out = final.copy()
    oof_reg = _leer_csv(cfg.TABLES / "predicciones_oof_regresion_pli.csv")
    oof_cla = _leer_csv(cfg.TABLES / "predicciones_oof_clasificacion_riesgo.csv")

    if out.empty and oof_reg is not None and "id_muestra" in oof_reg.columns:
        out = oof_reg[["id_muestra"]].drop_duplicates().copy()
    if out.empty:
        return out

    if oof_reg is not None and not oof_reg.empty:
        reg = oof_reg.copy()
        if "id_muestra" not in reg.columns and len(reg) == len(final):
            reg["id_muestra"] = final["id_muestra"].to_numpy()
        if "id_muestra" in reg.columns and "y_predicho_oof" in reg.columns:
            reg["PLI_predicho_oof"] = np.expm1(
                pd.to_numeric(reg["y_predicho_oof"], errors="coerce")
            ).clip(lower=0)
            out = out.merge(
                reg[["id_muestra", "PLI_predicho_oof"]].drop_duplicates("id_muestra"),
                on="id_muestra", how="left",
            )

    if oof_cla is not None and not oof_cla.empty:
        cla = oof_cla.copy()
        if "id_muestra" not in cla.columns and len(cla) == len(final):
            cla["id_muestra"] = final["id_muestra"].to_numpy()
        if "id_muestra" in cla.columns:
            if "proba_oof" in cla.columns:
                proba = pd.to_numeric(cla["proba_oof"], errors="coerce")
                cla["prob_riesgo_alto_oof"] = proba
                cla["clase_predicha_oof"] = (
                    proba.ge(0.5).astype(float).where(proba.notna())
                )
            elif "y_predicho_oof" in cla.columns:
                cla["clase_predicha_oof"] = pd.to_numeric(
                    cla["y_predicho_oof"], errors="coerce"
                )
            cols = ["id_muestra"] + [
                c for c in ("prob_riesgo_alto_oof", "clase_predicha_oof")
                if c in cla.columns
            ]
            out = out.merge(
                cla[cols].drop_duplicates("id_muestra"), on="id_muestra", how="left"
            )

    for c in ("PLI_predicho", "prob_riesgo_alto", "clase_predicha",
              "PLI_predicho_oof", "prob_riesgo_alto_oof", "clase_predicha_oof"):
        if c not in out.columns:
            out[c] = np.nan

    out["PLI_predicho_mapa"] = out["PLI_predicho_oof"]
    out["fuente_pli"] = np.select(
        [out["PLI_predicho_mapa"].notna(), out["PLI_predicho"].notna()],
        ["OOF (fuera de fold)", "modelo final (in-sample)"],
        default="sin predicción",
    )
    out["PLI_predicho_mapa"] = out["PLI_predicho_mapa"].fillna(out["PLI_predicho"])

    out["prob_riesgo_alto_mapa"] = out["prob_riesgo_alto_oof"]
    out["fuente_prob"] = np.select(
        [out["prob_riesgo_alto_mapa"].notna(), out["prob_riesgo_alto"].notna()],
        ["OOF (fuera de fold)", "modelo final (in-sample)"],
        default="sin predicción",
    )
    out["prob_riesgo_alto_mapa"] = out["prob_riesgo_alto_mapa"].fillna(
        out["prob_riesgo_alto"]
    )
    out["clase_predicha_mapa"] = out["clase_predicha_oof"].fillna(
        out["clase_predicha"]
    )
    return out


def _partes_celda(codigo, zona: int | None = None) -> tuple[int, int, int] | None:
    """
    Devuelve ``(zona, este5, norte5)`` desde un código de celda.

    Acepta el formato histórico ``74_1633`` (sin zona) y el formato
    zoneado ``18_74_1633`` que usa el alcance Perú.
    """
    if codigo is None:
        return None
    try:
        if pd.isna(codigo):
            return None
    except (TypeError, ValueError):
        pass
    texto = str(codigo).strip()
    partes = texto.split("_")
    try:
        if len(partes) >= 3:
            z = int(float(partes[0]))
            e5 = int(float(partes[1]))
            n5 = int(float(partes[2]))
        elif len(partes) == 2:
            z = int(zona) if zona is not None else 19
            e5 = int(float(partes[0]))
            n5 = int(float(partes[1]))
        else:
            return None
    except (TypeError, ValueError):
        return None
    return z, e5, n5


def geometria_celda_5km(codigo, zona: int | None = None):
    """
    Reconstruye el polígono de una celda ``GRID_5KM``.

    El código identifica la esquina suroeste en unidades de 5 km; se usan las
    cuatro esquinas UTM y se reproyectan, no un rectángulo lat/lon. Si el
    código incluye la zona (``18_74_1633``), se usa esa zona; si no, se usa
    ``zona`` (19 por defecto para compatibilidad con Moquegua).
    """
    partes = _partes_celda(codigo, zona)
    if partes is None:
        return None
    z, e5, n5 = partes
    e0 = e5 * 5000
    n0 = n5 * 5000
    esquinas = [(e0, n0), (e0 + 5000, n0), (e0 + 5000, n0 + 5000), (e0, n0 + 5000)]
    lats, lons = utm_a_latlon(
        [c[0] for c in esquinas], [c[1] for c in esquinas], zona=z
    )
    return [[float(la), float(lo)] for la, lo in zip(lats, lons)]


def _color_bins(valor, bins, colores) -> str:
    try:
        if pd.isna(valor):
            return "#bdbdbd"
        x = float(valor)
    except (TypeError, ValueError):
        return "#bdbdbd"
    idx = int(np.digitize([x], bins[1:-1], right=False)[0])
    return colores[min(max(idx, 0), len(colores) - 1)]


def _color_modo(r: pd.Series, modo: str) -> str:
    if modo == "nivel_riesgo":
        return COLORES_NIVEL.get(str(r.get("nivel_riesgo", "Sin dato")), "#777777")
    if modo == "PLI":
        return _color_bins(r.get("PLI"), BINS_PLI, COLORES_PLI)
    if modo == "PLI_ingemmet":
        return _color_bins(r.get("PLI_ingemmet"), BINS_PLI, COLORES_PLI)
    if modo == "delta_PLI_ingemmet":
        return _color_bins(
            r.get("delta_PLI_ingemmet"), BINS_DELTA_PLI, COLORES_DELTA_PLI
        )
    if modo == "PLI_predicho_mapa":
        return _color_bins(r.get("PLI_predicho_mapa"), BINS_PLI, COLORES_PLI)
    if modo == "prob_riesgo_alto_mapa":
        return _color_bins(r.get("prob_riesgo_alto_mapa"), BINS_PROB, COLORES_PROB)
    if modo == "clase_predicha_mapa":
        valor = r.get("clase_predicha_mapa")
        if pd.isna(valor):
            return "#bdbdbd"
        return COLORES_CLASE.get(float(valor), "#777777")
    if modo in {"cluster_kmeans", "cluster_gmm"}:
        valor = r.get(modo)
        if pd.isna(valor):
            return "#bdbdbd"
        return PALETA_CLUSTER[int(valor) % len(PALETA_CLUSTER)]
    return "#777777"


def _texto_cluster(valor, etiquetas: dict[int, str]) -> str:
    if pd.isna(valor):
        return "s/d"
    try:
        c = int(valor)
    except (TypeError, ValueError):
        return "s/d"
    return etiquetas.get(c, f"C{c}")


def _popup_muestra(r: pd.Series, etiquetas_km: dict[int, str]) -> str:
    nivel = html.escape(str(r.get("nivel_riesgo", "Sin dato")))
    punto = html.escape(str(r.get("PUNTO_NORMALIZADO", "s/d")))
    distrito = html.escape(str(r.get("DISTRITO", "s/d")))
    fecha = html.escape(str(r.get("fecha", ""))[:10])
    id_m = html.escape(str(r.get("id_muestra", "")))
    metal_norma = html.escape(str(r.get("metal_dominante_normativo", "s/d")))
    metal_cf = html.escape(str(r.get("metal_dominante", "s/d")))
    cluster_km = html.escape(_texto_cluster(r.get("cluster_kmeans"), etiquetas_km))
    cluster_gmm = html.escape(_texto_cluster(r.get("cluster_gmm"), {}))
    anomalia = "Sí" if _es_verdadero(r.get("es_anomalia")) else "No"

    pli_p = r.get("PLI_predicho_mapa")
    if pd.notna(pli_p):
        fuente = html.escape(str(r.get("fuente_pli", "")))
        pli_p_txt = (
            f"{float(pli_p):.2f} "
            f"<span style='color:#666;font-size:10px;'>({fuente})</span>"
        )
    else:
        pli_p_txt = "s/d"

    prob = r.get("prob_riesgo_alto_mapa")
    if pd.notna(prob):
        fuente = html.escape(str(r.get("fuente_prob", "")))
        prob_txt = (
            f"{float(prob):.3f} "
            f"<span style='color:#666;font-size:10px;'>({fuente})</span>"
        )
    else:
        prob_txt = "s/d"

    clase = r.get("clase_predicha_mapa")
    if pd.isna(clase):
        clase_txt = "s/d"
    else:
        clase_txt = ETIQUETAS_CLASE.get(float(clase), "s/d")

    return (
        "<div style='font-size:12px;line-height:1.45;'>"
        f"<b>{punto}</b><br>"
        f"{distrito} · {fecha}<br>"
        f"Nivel de riesgo: <b>{nivel}</b><br>"
        f"Metales &gt; PEL: {_fmt(r.get('n_metales_sobre_pel'), 0)} / 8 · "
        f"&gt; ISQG: {_fmt(r.get('n_metales_sobre_isqg'), 0)} / 8<br>"
        f"PLI: <b>{_fmt(r.get('PLI'))}</b> · RI: {_fmt(r.get('RI'), 0)}<br>"
        f"Metal dominante (norma): {metal_norma}<br>"
        f"Metal más enriquecido (CF): {metal_cf}<br>"
        f"Cluster K-Means: {cluster_km}<br>"
        f"Cluster GMM: {cluster_gmm}<br>"
        f"Anomalía (Isolation Forest): <b>{anomalia}</b>"
        "<hr style='margin:5px 0;border:none;border-top:1px solid #ddd;'>"
        f"PLI predicho: <b>{pli_p_txt}</b><br>"
        f"Prob. exceder PEL: <b>{prob_txt}</b><br>"
        f"Clase predicha: <b>{clase_txt}</b><br>"
        "<span style='color:#666;font-size:10px;'>"
        "OOF = predicción fuera de fold. La clase predicha no es un nivel normativo."
        "</span>"
        f"<br><span style='color:#888;font-size:9px;'>{id_m}</span>"
        "</div>"
    )


def _popup_anomalia(r: pd.Series) -> str:
    punto = html.escape(str(r.get("PUNTO_NORMALIZADO", "s/d")))
    distrito = html.escape(str(r.get("DISTRITO", "s/d")))
    fecha = html.escape(str(r.get("fecha", ""))[:10])
    return (
        f"<b>{punto}</b><br>"
        f"{distrito} · {fecha}<br>"
        "Anomalía Isolation Forest (percentil 95)<br>"
        f"Score: {_fmt(r.get('anomalia_score'), 3)}"
    )


def _popup_celda(r: pd.Series) -> str:
    celda = html.escape(str(r.get("GRID_5KM", "s/d")))
    distrito = html.escape(str(r.get("distrito", "s/d")))
    nivel = html.escape(str(r.get("nivel_riesgo", "s/d")))
    metal = html.escape(str(r.get("metal_dominante_normativo", "s/d")))
    return (
        f"<b>Celda {celda}</b><br>"
        f"Distrito: {distrito}<br>"
        f"Muestras: {_fmt(r.get('n_muestras'), 0)} · "
        f"Puntos: {_fmt(r.get('n_puntos'), 0)}<br>"
        f"Nivel de riesgo máximo: <b>{nivel}</b><br>"
        f"% Alto/Muy alto: {_fmt(r.get('pct_alto'), 1, ' %')} "
        f"(IC95 inf. {_fmt(r.get('pct_alto_ic95_inf'), 1, ' %')})<br>"
        f"PLI mediano: {_fmt(r.get('PLI_mediano'))}<br>"
        f"Máx. metales &gt; PEL: {_fmt(r.get('max_metales_sobre_pel'), 0)} / 8<br>"
        f"Metal dominante (norma): {metal}"
    )


def _preparar_ingemmet_mapa(
    d: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame | None]:
    """Calcula el PLI con el fondo regional INGEMMET para el mapa de Moquegua."""
    vacio = pd.Series(dtype=float)
    if cfg.ALCANCE != "moquegua":
        return d, vacio, None
    if not all(m in d.columns for m in cfg.METALES_INDICE):
        return d, vacio, None
    try:
        datos = geoquimica_ingemmet.cargar_fondo_moquegua()
        if datos is None or datos.empty:
            return d, vacio, None
        fondo = indices.fondo_regional_ingemmet(
            cfg.METALES_INDICE, percentil=50, alcance="moquegua", datos=datos
        )
        if len(fondo) < 4:
            return d, vacio, None
        d = d.copy()
        d["PLI_ingemmet"] = indices.calcular_indices(
            d, cfg.METALES_INDICE, fondo=fondo
        )["PLI"]
        pli_local = (
            pd.to_numeric(d["PLI"], errors="coerce")
            if "PLI" in d.columns
            else pd.Series(np.nan, index=d.index, dtype=float)
        )
        d["delta_PLI_ingemmet"] = d["PLI_ingemmet"] - pli_local
        return d, fondo, datos
    except Exception as exc:  # el mapa debe generarse aun sin la capa regional
        LOG.warning("No se pudo incorporar el fondo INGEMMET al mapa: %s", exc)
        return d, vacio, None


def _capa_celdas(zonas: pd.DataFrame, nombre: str, zona: int | None = None):
    import folium

    fg = folium.FeatureGroup(name=nombre)
    for _, r in zonas.iterrows():
        geom = geometria_celda_5km(r.get("GRID_5KM"), zona=zona)
        if geom is None:
            continue
        nivel = str(r.get("nivel_riesgo", "Sin dato"))
        color = COLORES_NIVEL.get(nivel, "#777777")
        folium.Polygon(
            locations=geom, color=color, weight=1.5, fill=True,
            fill_color=color, fill_opacity=0.18,
            popup=folium.Popup(_popup_celda(r), max_width=300),
            tooltip=f"Celda {r.get('GRID_5KM')} · {nivel}",
        ).add_to(fg)
    return fg


def _leyenda_html(titulo: str, filas: list[tuple[str, str]], nota: str = "") -> str:
    cuerpo = "".join(
        "<div style='margin:1px 0;'>"
        f"<span style='color:{color};font-size:15px;text-shadow:0 0 1px #333;'>"
        f"●</span> {texto}</div>"
        for color, texto in filas
    )
    nota_html = (
        f"<div style='margin-top:4px;color:#555;font-size:10.5px;'>{nota}</div>"
        if nota else ""
    )
    return f"<b>{titulo}</b>{cuerpo}{nota_html}"


def _conteo_bins(serie, bins) -> list[int]:
    s = pd.to_numeric(serie, errors="coerce").dropna()
    if s.empty:
        return [0] * (len(bins) - 1)
    idx = np.digitize(s.to_numpy(dtype=float), bins[1:-1], right=False)
    return np.bincount(idx, minlength=len(bins) - 1)[:len(bins) - 1].tolist()


def _leyenda_riesgo(d: pd.DataFrame) -> str:
    conteo = d["nivel_riesgo"].value_counts()
    criterios = {
        "Bajo": "ningún metal &gt; ISQG",
        "Medio": "≥1 metal &gt; ISQG",
        "Alto": "≥1 metal &gt; PEL",
        "Muy alto": "≥3 metales &gt; PEL",
        "Sin dato": "sin metales del índice",
    }
    filas = [
        (COLORES_NIVEL[n], f"<b>{n}</b> ({int(conteo.get(n, 0))}) – {criterios[n]}")
        for n in ["Bajo", "Medio", "Alto", "Muy alto", "Sin dato"]
    ]
    return _leyenda_html(
        "Nivel de riesgo (CCME ISQG/PEL)", filas,
        "Anclado en guías CCME; no es un umbral arbitrario de PLI.",
    )


def _leyenda_pli(titulo: str, serie, nota: str) -> str:
    conteo = _conteo_bins(serie, BINS_PLI)
    filas = [
        (color, f"{etiqueta} ({n})")
        for color, etiqueta, n in zip(COLORES_PLI, ETIQUETAS_PLI, conteo)
    ]
    return _leyenda_html(titulo, filas, nota)


def _leyenda_bins(titulo: str, serie, bins, colores, etiquetas, nota: str) -> str:
    conteo = _conteo_bins(serie, bins)
    filas = [
        (color, f"{etiqueta} ({n})")
        for color, etiqueta, n in zip(colores, etiquetas, conteo)
    ]
    return _leyenda_html(titulo, filas, nota)


def _leyenda_delta_pli(serie) -> str:
    return _leyenda_bins(
        "Cambio de PLI (INGEMMET − P25 local)", serie,
        BINS_DELTA_PLI, COLORES_DELTA_PLI, ETIQUETAS_DELTA_PLI,
        "Valores negativos = el PLI baja al usar el fondo regional INGEMMET. "
        "Es una sensibilidad; no es un nivel normativo.",
    )


def _leyenda_clusters(titulo: str, serie, etiquetas: dict[int, str]) -> str:
    conteo = pd.to_numeric(serie, errors="coerce").dropna().astype(int).value_counts()
    filas = [
        (PALETA_CLUSTER[int(c) % len(PALETA_CLUSTER)],
         f"{html.escape(etiquetas.get(int(c), f'C{int(c)}'))} ({int(n)})")
        for c, n in conteo.sort_index().items()
    ]
    if not filas:
        filas = [("#bdbdbd", "Sin datos")]
    return _leyenda_html(
        titulo, filas,
        "Los clusters describen firmas químicas; no equivalen a niveles de riesgo.",
    )


def _leyenda_clase(serie) -> str:
    s = pd.to_numeric(serie, errors="coerce")
    filas = [
        (COLORES_CLASE[0.0], f"{ETIQUETAS_CLASE[0.0]} ({int((s == 0).sum())})"),
        (COLORES_CLASE[1.0], f"{ETIQUETAS_CLASE[1.0]} ({int((s == 1).sum())})"),
        ("#bdbdbd", f"Sin predicción ({int(s.isna().sum())})"),
    ]
    return _leyenda_html(
        "Clase predicha", filas,
        "Umbral 0,5 sobre la probabilidad OOF. No es un nivel normativo.",
    )


def _envolver_leyenda(modo: str, contenido: str, visible: bool = False) -> str:
    estilo = "display:block;" if visible else "display:none;"
    return (
        f"<div id='leyenda-{modo}' class='leyenda-mapa' "
        "style='position:fixed;bottom:64px;left:24px;z-index:9999;"
        "background:rgba(255,255,255,.96);padding:9px 11px;border:1px solid #bbb;"
        "border-radius:5px;font-size:11.5px;line-height:1.45;max-width:340px;"
        f"box-shadow:0 1px 5px rgba(0,0,0,.25);{estilo}'>{contenido}</div>"
    )


def _panel_controles(nombre_alcance: str = "Moquegua",
                     volver_href: str | None = None,
                     n_catastro: int = 0,
                     fondo_ingemmet: pd.Series | None = None,
                     n_ingemmet: int = 0) -> str:
    def opcion(valor: str) -> str:
        return f"<option value='{valor}'>{html.escape(MODOS_COLOR[valor])}</option>"

    opciones = (
        "<optgroup label='Observado'>"
        + opcion("nivel_riesgo") + opcion("PLI")
        + "</optgroup><optgroup label='Patrones (no son riesgo)'>"
        + opcion("cluster_kmeans") + opcion("cluster_gmm")
        + "</optgroup><optgroup label='Predicho'>"
        + opcion("PLI_predicho_mapa") + opcion("prob_riesgo_alto_mapa")
        + opcion("clase_predicha_mapa")
        + "</optgroup>"
    )
    if fondo_ingemmet is not None and len(fondo_ingemmet):
        opciones += (
            "<optgroup label='Sensibilidad de fondo'>"
            + opcion("PLI_ingemmet") + opcion("delta_PLI_ingemmet")
            + "</optgroup>"
        )
    bloque_catastro = ""
    if n_catastro:
        bloque_catastro = (
            "<div style='border-top:1px solid #ddd;margin-top:6px;padding-top:6px;'>"
            "<label style='display:block;font-weight:600;'>"
            "<input type='checkbox' id='ver-catastro' checked> "
            "Concesiones mineras</label>"
            "<div style='font-size:10.5px;color:#555;line-height:1.35;'>"
            f"{n_catastro:,} polígonos · clic en un polígono para ver nombre, "
            "estado legal, sustancia y superficie.</div>".replace(
                f"{n_catastro:,}", f"{n_catastro:,}".replace(",", " ")
            )
            + "</div>"
            "<div id='catastro-nota' style='font-size:10px;color:#777;'></div>"
            "<div style='font-size:10px;color:#555;margin-top:3px;line-height:1.45;'>"
            "<span style='color:#6a3d9a;'>■</span> Titulado · "
            "<span style='color:#1b9e77;'>■</span> En trámite<br>"
            "<span style='color:#a6761d;'>■</span> Cantera/planta · "
            "<span style='color:#777777;'>■</span> Extinguido/cautelar"
            "</div></div>"
        )
    bloque_ingemmet = ""
    if fondo_ingemmet is not None and len(fondo_ingemmet):
        valores = " · ".join(
            f"{SIMBOLOS_METALES.get(m, m)} {float(v):g}"
            for m, v in fondo_ingemmet.items()
            if pd.notna(v)
        )
        detalle = (
            f"{n_ingemmet:,} sedimentos de quebrada (GEOCATMIN, 2000/2013). "
            if n_ingemmet else ""
        )
        bloque_ingemmet = (
            "<div style='border-top:1px solid #ddd;margin-top:6px;padding-top:6px;'>"
            "<div style='font-weight:600;'>Fondo regional INGEMMET</div>"
            "<div style='font-size:10px;color:#555;line-height:1.35;'>"
            f"{detalle}"
            f"Mediana (mg/kg): {html.escape(valores)}.<br>"
            "Referencia externa de prospección; no es monitoreo OEFA. "
            "En «Color de los puntos» puedes ver el PLI con este fondo y su cambio."
            "</div></div>"
        )
    enlace = ""
    if volver_href:
        enlace = (
            "<a href='" + html.escape(volver_href) + "' "
            "style='display:block;margin-bottom:7px;font-size:11px;color:#0b6e99;"
            "text-decoration:none;'>← Cambiar alcance (Moquegua / Perú)</a>"
        )
    return (
        "<div id='panel-mapa' style='position:fixed;top:10px;right:12px;z-index:9999;"
        "background:rgba(255,255,255,.97);padding:10px 12px;border:1px solid #bbb;"
        "border-radius:5px;font-size:12px;width:250px;box-shadow:0 1px 5px rgba(0,0,0,.25);'>"
        + enlace
        + "<div style='font-weight:700;font-size:13px;margin-bottom:6px;'>"
        f"Focos críticos · {html.escape(nombre_alcance)}</div>"
        "<label for='modo-color' style='display:block;font-weight:600;'>"
        "Color de los puntos</label>"
        "<select id='modo-color' style='width:100%;margin:2px 0 7px 0;padding:3px;'>"
        f"{opciones}</select>"
        "<label for='celdas' style='display:block;font-weight:600;'>"
        "Celdas de 5 × 5 km</label>"
        "<select id='celdas' style='width:100%;margin:2px 0 7px 0;padding:3px;'>"
        "<option value='ninguna'>No mostrar</option>"
        "<option value='top'>Top 15 críticas</option>"
        "<option value='todas'>Todas</option></select>"
        "<label style='display:block;margin:5px 0;'>"
        "<input type='checkbox' id='ver-anomalias' checked> "
        "Anomalías (Isolation Forest)</label>"
        + bloque_catastro
        + bloque_ingemmet
        + "<div style='font-size:10.5px;color:#555;border-top:1px solid #ddd;"
        "padding-top:5px;margin-top:5px;'>"
        "Los clusters describen patrones químicos; no son niveles de riesgo.</div>"
        "</div>"
    )


def _datos_mapa(d: pd.DataFrame) -> list[dict]:
    """Registros compactos para que el mapa se pinte y coloree desde JS."""

    def num(valor, dec: int | None = None):
        try:
            if pd.isna(valor):
                return None
            x = float(valor)
            if not np.isfinite(x):
                return None
            return round(x, dec) if dec is not None else x
        except (TypeError, ValueError):
            return None

    def texto(valor) -> str:
        if valor is None:
            return ""
        try:
            if pd.isna(valor):
                return ""
        except (TypeError, ValueError):
            pass
        return str(valor)

    datos = []
    for _, r in d.iterrows():
        datos.append({
            "la": num(r.get("lat"), 6),
            "lo": num(r.get("lon"), 6),
            "n": texto(r.get("nivel_riesgo")) or "Sin dato",
            "pli": num(r.get("PLI"), 3),
            "pli_ing": num(r.get("PLI_ingemmet"), 3),
            "dpli": num(r.get("delta_PLI_ingemmet"), 3),
            "ri": num(r.get("RI"), 1),
            "km": num(r.get("cluster_kmeans")),
            "gm": num(r.get("cluster_gmm")),
            "an": 1 if _es_verdadero(r.get("es_anomalia")) else 0,
            "pp": num(r.get("PLI_predicho_mapa"), 3),
            "fp": texto(r.get("fuente_pli")) or "sin predicción",
            "pr": num(r.get("prob_riesgo_alto_mapa"), 4),
            "fr": texto(r.get("fuente_prob")) or "sin predicción",
            "cl": num(r.get("clase_predicha_mapa")),
            "pu": texto(r.get("PUNTO_NORMALIZADO")) or "s/d",
            "di": texto(r.get("DISTRITO")) or "s/d",
            "fe": texto(r.get("fecha"))[:10],
            "id": texto(r.get("id_muestra")),
            "mn": texto(r.get("metal_dominante_normativo")) or "s/d",
            "mc": texto(r.get("metal_dominante")) or "s/d",
            "ni": num(r.get("n_metales_sobre_isqg")),
            "np": num(r.get("n_metales_sobre_pel")),
        })
    return datos


def _script_controles(mapa, capa_muestras, capas_celdas: dict,
                      fg_anom, datos: list[dict],
                      etiquetas_km: dict[int, str],
                      capa_catastro: dict | None = None) -> str:
    def objeto_capas(dic: dict) -> str:
        return "{" + ",".join(
            f"{json.dumps(k)}: {v.get_name()}" for k, v in dic.items()
        ) + "}"

    celdas_js = objeto_capas(capas_celdas)
    leyendas_js = "{" + ",".join(
        f"{json.dumps(k)}: {json.dumps('leyenda-' + k)}" for k in MODOS_COLOR
    ) + "}"
    datos_json = json.dumps(
        datos, ensure_ascii=False, separators=(",", ":")
    ).replace("</", "<\\/")
    catastro_json = json.dumps(
        capa_catastro if isinstance(capa_catastro, dict) else {"meta": {}, "features": []},
        ensure_ascii=False, separators=(",", ":"),
    ).replace("</", "<\\/")
    etiquetas_json = json.dumps(
        {str(k): v for k, v in etiquetas_km.items()}, ensure_ascii=False
    )
    cabecera = (
        f"var MAPA = {mapa.get_name()};\n"
        f"var CAPA = {capa_muestras.get_name()};\n"
        f"var CELDAS = {celdas_js};\n"
        f"var ANOMALIAS = {fg_anom.get_name()};\n"
        f"var LEYENDAS = {leyendas_js};\n"
        f"var DATOS = {datos_json};\n"
        f"var CATASTRO = {catastro_json};\n"
        f"var ETIQUETAS_CLUSTER = {etiquetas_json};\n"
        f"var PALETA = {json.dumps(PALETA_CLUSTER)};\n"
        f"var COLORES_NIVEL = {json.dumps(COLORES_NIVEL)};\n"
        f"var BINS_PLI = {json.dumps(BINS_PLI[:-1])};\n"
        f"var COLORES_PLI = {json.dumps(COLORES_PLI)};\n"
        f"var BINS_DELTA_PLI = {json.dumps(BINS_DELTA_PLI[:-1])};\n"
        f"var COLORES_DELTA_PLI = {json.dumps(COLORES_DELTA_PLI)};\n"
        f"var BINS_PROB = {json.dumps(BINS_PROB[:-1])};\n"
        f"var COLORES_PROB = {json.dumps(COLORES_PROB)};\n"
        f"var COLORES_CLASE = {json.dumps({str(int(k)): v for k, v in COLORES_CLASE.items()})};\n"
    )
    cuerpo = r"""
var MARCADORES = [];
var CAPA_CATASTRO = null;
var CAT_DATOS = null;
var CAT_MAX = 5000;

function esc(v) {
  if (v === null || v === undefined || v === '') { return 's/d'; }
  return String(v).replace(/[&<>"']/g, function (c) {
    return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
  });
}
function fmt(v, dec) {
  if (v === null || v === undefined || isNaN(v)) { return 's/d'; }
  return Number(v).toFixed(dec === undefined ? 2 : dec);
}
function etiquetaCluster(v) {
  if (v === null || v === undefined) { return 's/d'; }
  var k = String(Math.trunc(v));
  return ETIQUETAS_CLUSTER[k] || ('C' + k);
}
function popupMuestra(d) {
  var pliP = (d.pp === null) ? 's/d' :
    fmt(d.pp, 2) + " <span style='color:#666;font-size:10px;'>(" + esc(d.fp) + ")</span>";
  var prob = (d.pr === null) ? 's/d' :
    fmt(d.pr, 3) + " <span style='color:#666;font-size:10px;'>(" + esc(d.fr) + ")</span>";
  var clase = (d.cl === null) ? 's/d' :
    (Number(d.cl) === 1 ? 'Excede ≥1 PEL' : 'No excede ≥1 PEL');
  return "<div style='font-size:12px;line-height:1.45;'>" +
    "<b>" + esc(d.pu) + "</b><br>" +
    esc(d.di) + " · " + esc(d.fe) + "<br>" +
    "Nivel de riesgo: <b>" + esc(d.n) + "</b><br>" +
    "Metales &gt; PEL: " + fmt(d.np, 0) + " / 8 · " +
    "&gt; ISQG: " + fmt(d.ni, 0) + " / 8<br>" +
    "PLI: <b>" + fmt(d.pli) + "</b> · RI: " + fmt(d.ri, 0) + "<br>" +
    "PLI con fondo INGEMMET: <b>" +
    (d.pli_ing === null ? 's/d' : fmt(d.pli_ing)) + "</b>" +
    (d.dpli === null ? "" :
      " · Δ " + (Number(d.dpli) > 0 ? "+" : "") + fmt(d.dpli)) +
    " <span style='color:#666;font-size:10px;'>(sensibilidad)</span><br>" +
    "PLI &gt; 1: " +
    (d.pli === null ? 's/d' : (Number(d.pli) > 1 ? 'Sí' : 'No')) +
    (d.pli_ing === null ? "" :
      " → " + (Number(d.pli_ing) > 1 ? 'Sí' : 'No')) + "<br>" +
    "Metal dominante (norma): " + esc(d.mn) + "<br>" +
    "Metal más enriquecido (CF): " + esc(d.mc) + "<br>" +
    "Cluster K-Means: " + esc(etiquetaCluster(d.km)) + "<br>" +
    "Cluster GMM: " + esc(etiquetaCluster(d.gm)) + "<br>" +
    "Anomalía (Isolation Forest): <b>" + (d.an ? 'Sí' : 'No') + "</b>" +
    "<hr style='margin:5px 0;border:none;border-top:1px solid #ddd;'>" +
    "PLI predicho: <b>" + pliP + "</b><br>" +
    "Prob. exceder PEL: <b>" + prob + "</b><br>" +
    "Clase predicha: <b>" + clase + "</b><br>" +
    "<span style='color:#666;font-size:10px;'>OOF = predicción fuera de fold. " +
    "La clase predicha no es un nivel normativo.</span>" +
    "<br><span style='color:#888;font-size:9px;'>" + esc(d.id) + "</span>" +
    "</div>";
}
function popupConcesion(f) {
  var sust = (CATASTRO.meta && CATASTRO.meta.sustancias &&
    CATASTRO.meta.sustancias[f[2]]) || f[2] || 's/d';
  var h = f[3];
  var sup = (h === null || h === undefined || h === '' || isNaN(Number(h))) ? 's/d' :
    Number(h).toLocaleString('es-PE', {maximumFractionDigits: 2}) + ' ha';
  return "<div style='font-size:12px;line-height:1.45;'>" +
    "<div style='color:#555;font-size:10px;text-transform:uppercase;" +
    "letter-spacing:.03em;'>Concesión minera</div>" +
    "<b>" + esc(f[0]) + "</b><br>" +
    "Estado legal: <b>" + esc(f[1]) + "</b><br>" +
    "Sustancia: <b>" + esc(sust) + "</b><br>" +
    "Superficie: <b>" + sup + "</b>" +
    "<hr style='margin:5px 0;border:none;border-top:1px solid #ddd;'>" +
    "<span style='color:#666;font-size:10.5px;'>Titular: " + esc(f[4]) + "<br>" +
    "Código: " + esc(f[5]) + " · Distrito: " + esc(f[6]) + "</span>" +
    "</div>";
}
function colorConcesion(estado) {
  var s = String(estado || '').toLowerCase();
  if (s.indexOf('titulado') >= 0 || s.indexOf('acumulaci') >= 0) { return '#6a3d9a'; }
  if (s.indexOf('trámite') >= 0 || s.indexOf('tramite') >= 0) { return '#1b9e77'; }
  if (s.indexOf('cantera') >= 0 || s.indexOf('planta') >= 0 ||
      s.indexOf('relave') >= 0) { return '#a6761d'; }
  if (s.indexOf('ext') >= 0 || s.indexOf('retiro') >= 0 ||
      s.indexOf('cautelar') >= 0) { return '#777777'; }
  return '#6a3d9a';
}
function prepararCatastro() {
  var feats = (CATASTRO && CATASTRO.features) ? CATASTRO.features : [];
  return feats.map(function (f) {
    var b = [90, 180, -90, -180];
    (f[7] || []).forEach(function (ring) {
      ring.forEach(function (p) {
        if (p[0] < b[0]) { b[0] = p[0]; }
        if (p[1] < b[1]) { b[1] = p[1]; }
        if (p[0] > b[2]) { b[2] = p[0]; }
        if (p[1] > b[3]) { b[3] = p[1]; }
      });
    });
    return {f: f, b: b};
  });
}
function mostrarNotaCatastro(texto) {
  var el = document.getElementById('catastro-nota');
  if (el) { el.textContent = texto || ''; }
}
function dibujarCatastro() {
  if (!CAPA_CATASTRO) { return; }
  if (!CAT_DATOS) { CAT_DATOS = prepararCatastro(); }
  CAPA_CATASTRO.clearLayers();
  var bounds = MAPA.getBounds();
  if (!bounds) { return; }
  var sur = bounds.getSouth(), norte = bounds.getNorth();
  var oeste = bounds.getWest(), este = bounds.getEast();
  var mostrados = 0, total = CAT_DATOS.length, truncado = false;
  for (var i = 0; i < CAT_DATOS.length; i++) {
    var item = CAT_DATOS[i], b = item.b;
    if (b[2] < sur || b[0] > norte || b[3] < oeste || b[1] > este) { continue; }
    if (mostrados >= CAT_MAX) { truncado = true; break; }
    var f = item.f;
    var col = colorConcesion(f[1]);
    (f[7] || []).forEach(function (ring) {
      var poly = L.polygon(ring, {
        pane: 'pane-catastro', color: col, weight: 1.15, opacity: 0.9,
        fill: true, fillColor: col, fillOpacity: 0.045
      });
      poly.bindPopup(popupConcesion(f), {maxWidth: 340});
      poly.bindTooltip(esc(f[0]), {sticky: true, opacity: 0.9});
      CAPA_CATASTRO.addLayer(poly);
    });
    mostrados += 1;
  }
  if (truncado) {
    mostrarNotaCatastro('Mostrando ' + mostrados + ' de ' + total +
      ' polígonos; acerca el mapa para ver más.');
  } else if (total > 0) {
    mostrarNotaCatastro('Mostrando ' + mostrados + ' de ' + total +
      ' polígonos en vista.');
  }
}
function crearCapaCatastro() {
  if (CAPA_CATASTRO) { return CAPA_CATASTRO; }
  if (!MAPA.getPane('pane-catastro')) {
    var pane = MAPA.createPane('pane-catastro');
    pane.style.zIndex = 350;
  }
  CAPA_CATASTRO = L.featureGroup();
  return CAPA_CATASTRO;
}
function alternarCatastro(ver) {
  if (ver) {
    crearCapaCatastro();
    if (!MAPA.hasLayer(CAPA_CATASTRO)) { MAPA.addLayer(CAPA_CATASTRO); }
    dibujarCatastro();
  } else {
    if (CAPA_CATASTRO && MAPA.hasLayer(CAPA_CATASTRO)) {
      MAPA.removeLayer(CAPA_CATASTRO);
    }
    mostrarNotaCatastro('');
  }
}
function colorBins(v, bins, cols) {
  if (v === null || v === undefined || isNaN(v)) { return '#bdbdbd'; }
  var idx = 0;
  for (var i = 1; i < bins.length; i++) {
    if (Number(v) >= bins[i]) { idx = i; }
  }
  return cols[Math.min(idx, cols.length - 1)];
}
function colorModo(d, modo) {
  if (modo === 'nivel_riesgo') { return COLORES_NIVEL[d.n] || '#777777'; }
  if (modo === 'PLI') { return colorBins(d.pli, BINS_PLI, COLORES_PLI); }
  if (modo === 'PLI_ingemmet') { return colorBins(d.pli_ing, BINS_PLI, COLORES_PLI); }
  if (modo === 'delta_PLI_ingemmet') { return colorBins(d.dpli, BINS_DELTA_PLI, COLORES_DELTA_PLI); }
  if (modo === 'PLI_predicho_mapa') { return colorBins(d.pp, BINS_PLI, COLORES_PLI); }
  if (modo === 'prob_riesgo_alto_mapa') { return colorBins(d.pr, BINS_PROB, COLORES_PROB); }
  if (modo === 'clase_predicha_mapa') {
    if (d.cl === null) { return '#bdbdbd'; }
    return COLORES_CLASE[String(Number(d.cl))] || '#777777';
  }
  if (modo === 'cluster_kmeans') {
    if (d.km === null) { return '#bdbdbd'; }
    return PALETA[Math.trunc(d.km) % PALETA.length];
  }
  if (modo === 'cluster_gmm') {
    if (d.gm === null) { return '#bdbdbd'; }
    return PALETA[Math.trunc(d.gm) % PALETA.length];
  }
  return '#777777';
}
function alternarModo(modo) {
  MARCADORES.forEach(function (m, i) {
    m.setStyle({fillColor: colorModo(DATOS[i], modo)});
  });
  Object.keys(LEYENDAS).forEach(function (k) {
    var el = document.getElementById(LEYENDAS[k]);
    if (el) { el.style.display = (k === modo) ? 'block' : 'none'; }
  });
}
function alternarCeldas(valor) {
  Object.keys(CELDAS).forEach(function (k) {
    if (k === valor) { MAPA.addLayer(CELDAS[k]); } else { MAPA.removeLayer(CELDAS[k]); }
  });
}
function alternarAnomalias(ver) {
  if (ver) { MAPA.addLayer(ANOMALIAS); } else { MAPA.removeLayer(ANOMALIAS); }
}

DATOS.forEach(function (d) {
  if (d.la === null || d.lo === null) { return; }
  var m = L.circleMarker([d.la, d.lo], {
    radius: 5.5, color: '#333333', weight: 0.6, fill: true,
    fillColor: '#777777', fillOpacity: 0.88
  });
  m.bindPopup(popupMuestra(d), {maxWidth: 330});
  CAPA.addLayer(m);
  MARCADORES.push(m);
});

var selModo = document.getElementById('modo-color');
var selCeldas = document.getElementById('celdas');
var chkAnom = document.getElementById('ver-anomalias');
var chkCatastro = document.getElementById('ver-catastro');
if (selModo) { selModo.addEventListener('change', function (e) { alternarModo(e.target.value); }); }
if (selCeldas) { selCeldas.addEventListener('change', function (e) { alternarCeldas(e.target.value); }); }
if (chkAnom) { chkAnom.addEventListener('change', function (e) { alternarAnomalias(e.target.checked); }); }
if (chkCatastro) {
  chkCatastro.addEventListener('change', function (e) { alternarCatastro(e.target.checked); });
}
if (selModo) { alternarModo(selModo.value); }
if (selCeldas) { alternarCeldas(selCeldas.value); }
if (chkAnom) { alternarAnomalias(chkAnom.checked); }
if (chkCatastro && chkCatastro.checked) { alternarCatastro(true); }
MAPA.on('moveend', function () {
  if (chkCatastro && chkCatastro.checked && CAPA_CATASTRO &&
      MAPA.hasLayer(CAPA_CATASTRO)) {
    dibujarCatastro();
  }
});
"""
    return (
        "<script>\nwindow.addEventListener('load', function () {\n"
        + cabecera + cuerpo + "\n});\n</script>\n"
    )


# --------------------------------------------------------------------------
# Mapa interactivo
# --------------------------------------------------------------------------
def mapa_base(centro, zoom_start: int = 10):
    """
    Mapa Folium con lienzo claro de Esri y etiquetas de referencia.

    Se evita OpenStreetMap porque sus servidores bloquean las teselas cuando
    el HTML se abre con ``file://`` (sin Referer HTTP). El lienzo de Esri
    responde sin ese requisito y mantiene los puntos legibles.
    """
    import folium

    mapa = folium.Map(
        location=centro,
        zoom_start=zoom_start,
        tiles="Esri WorldGrayCanvas",
        attr="Tiles © Esri — Esri, DeLorme, NAVTEQ",
        control_scale=True,
    )
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
            "World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Labels © Esri",
        name="Etiquetas",
        overlay=True,
        control=False,
    ).add_to(mapa)
    return mapa


def mapa_folium(riesgo: pd.DataFrame, patrones: pd.DataFrame | None = None,
                predicciones=None, ruta=None,
                nombre_alcance: str | None = None,
                volver_href: str | None = None,
                catastro_datos: dict | bool | None = None) -> str | None:
    """
    Mapa HTML interactivo de focos críticos.

    Un único conjunto de marcadores se recolorea desde JavaScript según el modo
    elegido (riesgo observado, PLI, clusters, PLI/probabilidad/clase predichos).
    Así el archivo no duplica siete veces los popups y sigue siendo ligero para
    el Perú completo. Se añaden capas de celdas de 5 × 5 km, de anomalías y de
    concesiones mineras (catastro) cuando la capa está disponible.
    """
    import folium

    if catastro_datos is None:
        catastro_datos = cargar_capa_catastro()
    elif catastro_datos is False:
        catastro_datos = None
    n_catastro = len((catastro_datos or {}).get("features") or [])

    d = riesgo.dropna(subset=["COORD_ESTE", "COORD_NORTE"]).copy()
    if d.empty:
        return None
    d = _coords_latlon(d)
    d = d.dropna(subset=["lat", "lon"]).copy()
    if d.empty:
        return None

    d = _unir_por_id(
        d, patrones, ["cluster_kmeans", "cluster_gmm", "es_anomalia", "anomalia_score"]
    )
    pred = _predicciones_mapa(predicciones)
    d = _unir_por_id(d, pred, [
        "PLI_predicho", "PLI_predicho_oof", "PLI_predicho_mapa", "fuente_pli",
        "prob_riesgo_alto", "prob_riesgo_alto_oof", "prob_riesgo_alto_mapa",
        "fuente_prob", "clase_predicha", "clase_predicha_mapa",
    ])

    d, fondo_ingemmet, datos_ingemmet = _preparar_ingemmet_mapa(d)
    tiene_ingemmet = bool(
        "PLI_ingemmet" in d.columns and d["PLI_ingemmet"].notna().any()
    )

    if "nivel_riesgo" not in d.columns:
        d["nivel_riesgo"] = "Sin dato"
    d["nivel_riesgo"] = d["nivel_riesgo"].fillna("Sin dato").astype(str)
    for c in ("PLI", "PLI_ingemmet", "cluster_kmeans", "cluster_gmm",
              "PLI_predicho_mapa", "prob_riesgo_alto_mapa", "clase_predicha_mapa"):
        if c not in d.columns:
            d[c] = np.nan
    if "es_anomalia" not in d.columns:
        d["es_anomalia"] = False
    for c in ("fuente_pli", "fuente_prob"):
        if c not in d.columns:
            d[c] = "sin predicción"
        else:
            d[c] = d[c].fillna("sin predicción")

    etiquetas_km = _etiquetas_clusters(_cargar_perfil_clusters())

    centro = [float(d["lat"].mean()), float(d["lon"].mean())]
    mapa = mapa_base(centro, zoom_start=10)

    # Celdas 5 × 5 km: se dibujan debajo de los puntos.
    zonas = zonas_criticas(riesgo, top=None)
    capas_celdas = {}
    if not zonas.empty:
        capas_celdas["top"] = _capa_celdas(
            zonas.head(15), "Celdas 5×5 km (top 15)"
        )
        capas_celdas["todas"] = _capa_celdas(zonas, "Celdas 5×5 km (todas)")
        for capa in capas_celdas.values():
            capa.add_to(mapa)

    # Un solo grupo de marcadores; el color y el popup se resuelven en JS.
    capa_muestras = folium.FeatureGroup(name="Muestras")
    capa_muestras.add_to(mapa)

    fg_anom = folium.FeatureGroup(name="Anomalías (Isolation Forest)")
    for _, r in d[d["es_anomalia"].map(_es_verdadero)].iterrows():
        folium.CircleMarker(
            location=[r["lat"], r["lon"]], radius=8.5, color="#111111",
            weight=1.6, dash_array="3", fill=False,
            popup=folium.Popup(_popup_anomalia(r), max_width=300),
        ).add_to(fg_anom)
    fg_anom.add_to(mapa)

    n_ingemmet = int(len(datos_ingemmet)) if datos_ingemmet is not None else 0

    leyendas = {
        "nivel_riesgo": _leyenda_riesgo(d),
        "PLI": _leyenda_pli(
            "PLI observado", d["PLI"],
            "PLI observado; no es un nivel normativo.",
        ),
        "cluster_kmeans": _leyenda_clusters(
            "Cluster K-Means", d["cluster_kmeans"], etiquetas_km
        ),
        "cluster_gmm": _leyenda_clusters(
            "Cluster GMM", d["cluster_gmm"], {}
        ),
        "PLI_predicho_mapa": _leyenda_pli(
            "PLI predicho", d["PLI_predicho_mapa"],
            "Predicción fuera de fold (OOF) cuando existe; si no, modelo final "
            "(in-sample). No es un nivel normativo.",
        ),
        "prob_riesgo_alto_mapa": _leyenda_bins(
            "Prob. de exceder ≥1 PEL", d["prob_riesgo_alto_mapa"],
            BINS_PROB, COLORES_PROB, ETIQUETAS_PROB,
            "Probabilidad del clasificador; OOF cuando existe.",
        ),
        "clase_predicha_mapa": _leyenda_clase(d["clase_predicha_mapa"]),
    }
    if tiene_ingemmet:
        mediana_txt = ", ".join(
            f"{SIMBOLOS_METALES.get(m, m)} {float(v):g}"
            for m, v in fondo_ingemmet.items() if pd.notna(v)
        )
        pli_local = pd.to_numeric(d["PLI"], errors="coerce")
        pli_ing = pd.to_numeric(d["PLI_ingemmet"], errors="coerce")
        nota_ing = (
            "Fondo regional mediano de sedimentos de quebrada INGEMMET/GEOCATMIN "
            f"({mediana_txt} mg/kg). "
            f"PLI mediano: P25 local {pli_local.median():.2f} → INGEMMET "
            f"{pli_ing.median():.2f}; muestras con PLI > 1: "
            f"{100 * (pli_local > 1).mean():.1f} % → "
            f"{100 * (pli_ing > 1).mean():.1f} %. "
            "Referencia externa de prospección; no es monitoreo OEFA ni un "
            "nivel normativo."
        )
        leyendas["PLI_ingemmet"] = _leyenda_pli(
            "PLI con fondo INGEMMET", d["PLI_ingemmet"], nota_ing,
        )
        leyendas["delta_PLI_ingemmet"] = _leyenda_delta_pli(
            d["delta_PLI_ingemmet"]
        )
    html_leyendas = "".join(
        _envolver_leyenda(modo, contenido, visible=(modo == "nivel_riesgo"))
        for modo, contenido in leyendas.items()
    )
    mapa.get_root().html.add_child(folium.Element(html_leyendas))
    mapa.get_root().html.add_child(
        folium.Element(_panel_controles(
            nombre_alcance or cfg.ALCANCE_SPEC["nombre"], volver_href,
            n_catastro=n_catastro,
            fondo_ingemmet=fondo_ingemmet if tiene_ingemmet else None,
            n_ingemmet=n_ingemmet,
        ))
    )
    mapa.get_root().html.add_child(
        folium.Element(_script_controles(
            mapa, capa_muestras, capas_celdas, fg_anom,
            _datos_mapa(d), etiquetas_km,
            capa_catastro=catastro_datos,
        ))
    )

    if ruta is None:
        if cfg.ALCANCE == "peru":
            ruta = cfg.REPORTS / "mapa_focos.html"
        else:
            ruta = cfg.REPORTS / "mapa_focos_moquegua.html"
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    mapa.save(str(ruta))
    LOG.info("Mapa interactivo → %s (%.2f MB)", ruta, ruta.stat().st_size / 1024 / 1024)
    return str(ruta)


def mapa_combinado(rutas: dict | None = None, salida=None) -> str:
    """
    Envoltorio HTML con un botón para alternar entre Moquegua y todo el Perú.

    Cada alcance conserva su mapa individual (con todos sus controles) y este
    archivo solo los muestra en un iframe. Se usan rutas relativas para que
    funcione al abrir el archivo con ``file://``.
    """
    rutas = rutas or {
        "moquegua": cfg.ROOT / "reports" / "mapa_focos_moquegua.html",
        "peru": cfg.ROOT / "reports" / "peru" / "mapa_focos.html",
    }
    salida = Path(salida) if salida else (cfg.ROOT / "reports" / "mapa_focos.html")
    salida.parent.mkdir(parents=True, exist_ok=True)
    base = salida.parent

    def relativa(ruta) -> str:
        try:
            return Path(ruta).resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            return Path(ruta).resolve().as_uri()

    opciones = {
        "moquegua": {
            "titulo": "Moquegua",
            "detalle": "MVP original · 394 muestras · 7 distritos",
            "src": relativa(rutas.get("moquegua", "")),
        },
        "peru": {
            "titulo": "Perú completo",
            "detalle": "23 regiones · 6 385 muestras de sedimento",
            "src": relativa(rutas.get("peru", "")),
        },
    }
    datos_js = json.dumps(opciones, ensure_ascii=False)
    html_doc = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Focos críticos de sedimentos · Moquegua y Perú</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; font-family: "Segoe UI", Roboto, Arial, sans-serif; }
  #barra {
    height: 54px; display: flex; align-items: center; gap: 14px;
    padding: 0 16px; background: #10202c; color: #e9f2f7;
    box-shadow: 0 2px 8px rgba(0,0,0,.25); position: relative; z-index: 10;
  }
  #barra h1 { font-size: 15px; margin: 0 12px 0 0; font-weight: 700; white-space: nowrap; }
  .boton {
    border: 1px solid #4b6475; background: #1b3446; color: #e9f2f7;
    padding: 7px 14px; border-radius: 5px; cursor: pointer; font-size: 13px;
    display: flex; flex-direction: column; align-items: flex-start; line-height: 1.15;
  }
  .boton small { color: #a9bcc9; font-size: 10.5px; }
  .boton.activo { background: #0b6e99; border-color: #4fb3d9; }
  .boton.activo small { color: #d7eef8; }
  #abrir { margin-left: auto; color: #9ed7ef; font-size: 12px; text-decoration: none; }
  #abrir:hover { text-decoration: underline; }
  #marco { position: absolute; inset: 54px 0 0 0; width: 100%; height: calc(100% - 54px); border: 0; background: #f4f6f8; }
  #aviso { position: absolute; inset: 54px 0 0 0; display: none; place-items: center; color: #5b6b7c; font-size: 15px; text-align: center; padding: 24px; }
</style>
</head>
<body>
<div id="barra">
  <h1>Focos críticos de sedimentos</h1>
  <button class="boton activo" data-alcance="moquegua">Moquegua <small>MVP original</small></button>
  <button class="boton" data-alcance="peru">Perú completo <small>23 regiones</small></button>
  <a id="abrir" href="#" target="_blank" rel="noopener">Abrir mapa en pestaña nueva ↗</a>
</div>
<iframe id="marco" title="Mapa de focos críticos"></iframe>
<div id="aviso"></div>
<script>
var ALCANCES = __DATOS__;
var marco = document.getElementById('marco');
var aviso = document.getElementById('aviso');
var abrir = document.getElementById('abrir');
function mostrar(clave) {
  var cfg = ALCANCES[clave];
  if (!cfg) { return; }
  document.querySelectorAll('.boton').forEach(function (b) {
    b.classList.toggle('activo', b.dataset.alcance === clave);
  });
  abrir.href = cfg.src;
  marco.style.display = 'block';
  aviso.style.display = 'none';
  marco.src = cfg.src;
  document.title = 'Focos críticos · ' + cfg.titulo;
}
document.querySelectorAll('.boton').forEach(function (b) {
  b.addEventListener('click', function () { mostrar(b.dataset.alcance); });
});
mostrar('moquegua');
</script>
</body>
</html>
""".replace("__DATOS__", datos_js)
    salida.write_text(html_doc, encoding="utf-8")
    LOG.info("Mapa combinado → %s", salida)
    return str(salida)


# --------------------------------------------------------------------------
# Exportación (RF-18)
# --------------------------------------------------------------------------
def exportar_dataset_final(riesgo: pd.DataFrame, patrones: pd.DataFrame | None,
                           predicciones=None) -> pd.DataFrame:
    """
    Une índices, patrones y predicciones por ``id_muestra``.

    Las predicciones incluyen las del modelo final y, cuando existen, las
    predicciones fuera de fold (OOF) con su fuente explícita.
    """
    final = riesgo.copy()
    if patrones is not None:
        extra = patrones.drop(
            columns=[c for c in patrones.columns if c in final.columns], errors="ignore"
        )
        final = final.join(extra, how="left")
    pred = _predicciones_mapa(predicciones)
    if pred is not None and not pred.empty:
        cols = [c for c in pred.columns
                if c != "id_muestra" and c not in final.columns]
        if cols:
            if "id_muestra" in final.columns and "id_muestra" in pred.columns:
                final = final.merge(
                    pred[["id_muestra"] + cols], on="id_muestra", how="left"
                )
            else:
                final = final.join(pred[cols], how="left")
    for c in ("fuente_pli", "fuente_prob"):
        if c in final.columns:
            final[c] = final[c].fillna("sin predicción")
    guardar_csv(final, cfg.DATA_PROCESSED / "dataset_final.csv")
    return final


# --------------------------------------------------------------------------
# Checklist de aceptación (guía, sección 12)
# --------------------------------------------------------------------------
def checklist(estado: dict) -> pd.DataFrame:
    items = [
        ("El CSV crudo se transforma en un dataset ancho con un solo comando",
         estado.get("pipeline_un_comando", False), "python run_pipeline.py"),
        ("Existe un log con el número de filas eliminadas por cada regla",
         estado.get("log_limpieza", False), "reports/tables/log_limpieza.csv"),
        ("El porcentaje de datos censurados por parámetro está documentado",
         estado.get("censura", False), "reports/tables/censura_por_parametro.csv"),
        ("No hay fuga de datos: el target no depende de las entradas",
         estado.get("sin_fuga", False), "tests/test_no_leakage.py + verificar_no_fuga()"),
        ("Validación agrupada por punto o cuenca",
         estado.get("validacion_agrupada", False), f"GroupKFold por {cfg.COLUMNA_GRUPO}"),
        ("Al menos 3 modelos comparados con R², RMSE y MAE",
         estado.get("tres_modelos", False), "reports/tables/metricas_cv_regresion_pli.csv"),
        ("SHAP generado y los 5 factores principales interpretados",
         estado.get("shap", False), "reports/figures/16_shap_summary_*.png"),
        ("Mapa con zonas y focos críticos",
         estado.get("mapa", False), "reports/mapa_focos.html"),
        ("Tablero ejecutable localmente",
         estado.get("tablero", False), "streamlit run app/streamlit_app.py"),
        ("README con instrucciones para reproducir todo",
         estado.get("readme", False), "README.md"),
    ]
    tabla = pd.DataFrame(items, columns=["criterio", "cumplido", "evidencia"])
    tabla["cumplido"] = tabla["cumplido"].map({True: "✔", False: "✘"})
    guardar_csv(tabla, cfg.TABLES / "checklist_aceptacion.csv")
    return tabla


# --------------------------------------------------------------------------
# Resumen en Markdown
# --------------------------------------------------------------------------
def escribir_resumen(contexto: dict) -> str:
    r = contexto["resumen_eda"]
    modelos = contexto.get("modelos", {})
    nombre = cfg.ALCANCE_SPEC["nombre"]
    lineas = [
        f"# Resumen del MVP – Plataforma de priorización de monitoreo de sedimentos en {nombre}",
        "",
        "Resumen generado automáticamente por `run_pipeline.py`. "
        "Todas las cifras provienen de `reports/tables/`.",
        "",
        "## 1. Dataset",
        "",
        f"- **Muestras**: {r['n_muestras']} (una fila por muestra, formato ancho)",
        f"- **Puntos de muestreo**: {r['n_puntos']}",
        f"- **Periodo**: {r['anio_min']}–{r['anio_max']}",
        f"- **Parámetros con cobertura ≥ {int(100*cfg.COBERTURA_MIN_MODELO)} %**: {r['n_parametros_modelo']}",
        f"- **Parámetros con cobertura ≥ {int(100*cfg.COBERTURA_MIN_ANALISIS)} %**: {r['n_parametros_analisis']}",
    ]
    if cfg.ALCANCE == "peru":
        lineas.append(
            f"- **Regiones**: {r.get('n_departamentos', 's/d')} · "
            f"**Distritos**: {r.get('n_distritos', 's/d')}"
        )
    else:
        lineas.append(f"- **Distritos**: {', '.join(map(str, r['distritos']))}")
    lineas += [
        "",
        "## 2. Riesgo",
        "",
        f"- **PLI mediano**: {r['mediana_PLI']:.2f}",
        f"- **Muestras con PLI > 1** (sedimento deteriorado): {r['pct_riesgo_alto_pli']:.1f} %",
        f"- **Muestras que exceden el PEL** de al menos un metal: {r['pct_excede_pel']:.1f} %",
        "",
    ]
    nivel = r.get("nivel_riesgo_conteo") or {}
    if nivel:
        lineas += [
            "**Nivel de riesgo normativo** (anclado en guías CCME ISQG/PEL, "
            "no en un umbral arbitrario de PLI):",
            "",
            "| Nivel | Criterio | Muestras | % |",
            "|---|---|---:|---:|",
        ]
        criterios = {
            "Bajo": "ningún metal > ISQG",
            "Medio": "≥1 metal > ISQG",
            "Alto": "≥1 metal > PEL",
            "Muy alto": "≥3 metales > PEL",
            "Sin dato": "sin metales del índice",
        }
        for k in ["Bajo", "Medio", "Alto", "Muy alto", "Sin dato"]:
            n = int(nivel.get(k, 0))
            lineas.append(
                f"| {k} | {criterios[k]} | {n} | {100*n/max(r['n_muestras'],1):.1f} % |"
            )
        lineas.append("")
    lineas += [
        "## 3. Modelos supervisados",
        "",
    ]
    for tarea, info in modelos.items():
        lineas += [
            f"### {tarea}",
            "",
            f"- Target: `{info['target']}` — {info['descripcion']}",
            f"- Mejor modelo: **{info['mejor_nombre']}**",
            f"- n = {info['n_muestras']}, {info['n_features']} variables, "
            f"{info['n_grupos']} grupos espaciales",
            "",
            info["tabla"].to_markdown(index=False),
            "",
        ]
    lineas += [
        "## 4. Patrones",
        "",
        contexto.get("texto_patrones", ""),
        "",
        "## 5. Zonas críticas (celdas de 5 × 5 km)",
        "",
        "Zonas agregadas por celda UTM de 5 km, ordenadas por severidad normativa. "
        "Responden al objetivo de localizar zonas críticas y no solo puntos aislados.",
        "",
        contexto.get("texto_zonas", "") or "_(sin datos de grilla)_",
        "",
        "## 6. Checklist de aceptación",
        "",
        contexto["checklist"].to_markdown(index=False),
        "",
        "## 7. Notas metodológicas",
        "",
        (
            "- **Tamaño muestral**: el alcance Perú reúne todas las muestras de "
            f"sedimento del OEFA ({r['n_muestras']} útiles, {r['n_parametros_analisis']} "
            "parámetros con cobertura suficiente). Moquegua es un subconjunto de "
            "este mismo universo y se reporta por separado."
            if cfg.ALCANCE == "peru" else
            "- **Tamaño muestral**: el plan vigente y el dataset coinciden en "
            f"{r['n_muestras']} muestras de sedimento de Moquegua (193 puntos y 53 expedientes); "
            f"hay {r['n_parametros_analisis']} parámetros con cobertura ≥ 10 % y "
            f"{r['n_parametros_modelo']} con cobertura ≥ 60 %."
        ),
        "- **Anti-fuga**: los 8 metales que componen el PLI/Igeo/RI "
        "(As, Cd, Cr, Cu, Hg, Ni, Pb, Zn) están prohibidos como entradas. "
        "La regresión del PLI usa litogénicos no normados, fisicoquímicos, "
        "granulometría, hidrocarburos, ratios y ubicación/tiempo; la "
        "clasificación de priorización usa solo variables pre-laboratorio "
        "(19 base + hist_unidad calculado por pliegue).",
        "- **Validación**: GroupKFold repetido (5 semillas) por punto normalizado, "
        "más hold-out temporal (entrena ≤2023, prueba 2024-2026) e IC bootstrap 95 %.",
        (
            "- **Fondo geoquímico (provisional)**: P25 nacional (todas las muestras del Perú) "
            "como escenario principal, con sensibilidad a P10/P25/P50 y a la "
            "corteza de Turekian & Wedepohl. El fondo es distinto del usado en "
            "Moquegua, por lo que los PLI de ambos alcances no deben compararse "
            "valor a valor, sino por su distribución y su nivel normativo. "
            "El escenario regional INGEMMET (GEOCATMIN, sedimentos de quebrada) "
            "está calculado para Moquegua; el plan exige un fondo regional publicado "
            "también para el alcance nacional."
            if cfg.ALCANCE == "peru" else
            "- **Fondo geoquímico**: P25 local como escenario principal, con "
            "sensibilidad a P10/P25/P50, a la corteza de Turekian & Wedepohl y a la "
            "mediana regional de 541 sedimentos de quebrada del INGEMMET "
            "(GEOCATMIN, capa Sedimentos de Quebrada, REGION='Moquegua'; valores "
            "<LD sustituidos por LD/2). El escenario INGEMMET es una referencia "
            "externa de prospección (2000/2013), no monitoreo ambiental OEFA, y no "
            "entra como variable de los modelos. El plan exige que el fondo regional "
            "publicado sea el escenario principal; falta justificar comparabilidad "
            "metodológica y dominio litológico antes de promoverlo."
        ),
        "- **Guías**: CCME ISQG/PEL para 8 metales; Ni se complementa con "
        "NOAA ERL/ERM porque CCME no publica valor para ese metal.",
        "- **Estado frente al plan**: el fondo publicado, las variables cuenca y "
        "distancia a componentes mineros, la validación por expediente y por "
        "unidad espacial definida empíricamente, el baseline de frecuencia "
        "histórica por pliegue, el contraste con validación aleatoria, el SHAP "
        "del clasificador, la calibración, la etiqueta faltante de las muestras "
        "sin metales, la censura formal, la estabilidad de clusters, la "
        "documentación y la evaluación ISO/IEC 25010 están pendientes "
        "(ver README, sección 9).",
        "",
    ]
    texto = "\n".join(lineas)
    ruta = cfg.REPORTS / "RESUMEN_MVP.md"
    ruta.write_text(texto, encoding="utf-8")
    LOG.info("Resumen → %s", ruta)
    return texto
