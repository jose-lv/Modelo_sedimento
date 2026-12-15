"""Pruebas del fondo geoquímico regional de sedimentos (INGEMMET/GEOCATMIN)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import config as cfg
from src import geoquimica_ingemmet as geoq
from src import indices


def test_parsear_valor_maneja_censura_y_no_reportados():
    assert geoq.parsear_valor("8") == (8.0, False)
    assert geoq.parsear_valor(0.05) == (0.05, False)
    # '< LD' usa LD/2 por defecto y marca censurado.
    valor, censurado = geoq.parsear_valor("<0.01")
    assert valor == pytest.approx(0.005)
    assert censurado is True
    # '> x' conserva el valor reportado sin marcarlo como izquierdo.
    assert geoq.parsear_valor(">15") == (15.0, False)
    for faltante in (None, "", "N.R.", "N.R", "N/A"):
        out = geoq.parsear_valor(faltante)
        assert np.isnan(out[0])
        assert out[1] is False


def test_procesar_features_crea_columnas_canonicas():
    features = [
        {"attributes": {
            "CODIGO": "M-1", "NOMBRE_PROYECTO": "Franja 1", "ANO_DEL_P": "2000",
            "N_BOLETIN": "8", "REGION": "Moquegua", "CUENCA": "Cuenca Ilo-Moquegua",
            "LATITUD": "-17.1", "LONGITUD": "-71.0",
            "URL_BOLETIN": "https://example.test/8",
            "AS_PPM": "11", "CD_PPM": "1", "CR_PPM": "16", "CU_PPM": "74",
            "HG_PPM": "<0.01", "NI_PPM": "10", "PB_PPM": "6", "ZN_PPM": "56.4",
        }},
        {"attributes": {
            "CODIGO": "M-2", "NOMBRE_PROYECTO": "Tambo", "ANO_DEL_P": "2013",
            "N_BOLETIN": "43", "REGION": "Moquegua", "CUENCA": "Cuenca Tambo",
            "LATITUD": "-16.6", "LONGITUD": "-70.5",
            "URL_BOLETIN": "https://example.test/43",
            "AS_PPM": "6", "CD_PPM": "0.06", "CR_PPM": "14", "CU_PPM": "22.1",
            "HG_PPM": "0.04", "NI_PPM": "5.7", "PB_PPM": "6.3", "ZN_PPM": "40",
        }},
    ]
    df = geoq.procesar_features(features, factor_censura=0.5)
    assert len(df) == 2
    assert list(df["CODIGO"]) == ["M-1", "M-2"]
    for metal in cfg.METALES_INDICE:
        assert metal in df.columns
        assert f"censurado_{metal}" in df.columns
    assert df.loc[0, "Mercurio"] == pytest.approx(0.005)
    assert bool(df.loc[0, "censurado_Mercurio"]) is True
    assert bool(df.loc[1, "censurado_Mercurio"]) is False
    assert df.loc[0, "ANIO"] == 2000


def test_capa_procesada_ingemmet_moquegua_existe_y_es_coherente():
    ruta = geoq.ruta_fondo_moquegua()
    if not ruta.exists():
        pytest.skip("No existe la tabla procesada del fondo INGEMMET")
    df = geoq.cargar_fondo_moquegua()
    assert len(df) >= 500
    assert df["CODIGO"].is_unique
    assert set(df["REGION"].dropna()) == {"Moquegua"}
    for metal in cfg.METALES_INDICE:
        assert metal in df.columns
        assert df[metal].notna().sum() >= 500
        assert f"censurado_{metal}" in df.columns
    assert df["censurado_Mercurio"].sum() > 0
    meta = json.loads(geoq.ruta_meta_moquegua().read_text(encoding="utf-8"))
    assert meta["n_registros"] == len(df)
    assert meta["where"] == geoq.WHERE_MOQUEGUA
    assert meta["unidades"].startswith("mg/kg")


def _datos_regionales_sinteticos() -> pd.DataFrame:
    n = 4
    df = pd.DataFrame({
        "CUENCA": ["Cuenca A", "Cuenca A", "Cuenca B", "Cuenca B"],
        "Arsénico": [10.0, 20.0, 30.0, 40.0],
        "Cadmio": [0.1, 0.2, 0.3, 0.4],
        "Cromo": [5.0, 15.0, 25.0, 35.0],
        "Cobre": [20.0, 30.0, 40.0, 50.0],
        "Mercurio": [0.01, 0.02, 0.03, 0.04],
        "Níquel": [4.0, 8.0, 12.0, 16.0],
        "Plomo": [5.0, 10.0, 15.0, 20.0],
        "Zinc": [50.0, 60.0, 70.0, 80.0],
    })
    for metal in cfg.METALES_INDICE:
        df[f"censurado_{metal}"] = False
    df.loc[0, "censurado_Mercurio"] = True
    return df


def test_fondo_regional_ingemmet_usa_mediana_y_filtra_cuenca():
    datos = _datos_regionales_sinteticos()
    fondo = indices.fondo_regional_ingemmet(
        cfg.METALES_INDICE, percentil=50, alcance="moquegua", datos=datos
    )
    assert fondo["Arsénico"] == pytest.approx(25.0)
    assert fondo["Zinc"] == pytest.approx(65.0)

    fondo_a = indices.fondo_regional_ingemmet(
        ["Arsénico"], percentil=50, cuencas=["Cuenca A"], alcance="moquegua",
        datos=datos,
    )
    assert fondo_a["Arsénico"] == pytest.approx(15.0)


def test_fondo_regional_no_se_aplica_a_peru():
    fondo = indices.fondo_regional_ingemmet(alcance="peru")
    assert fondo.empty


def test_tabla_fondo_geoquimico_compara_escenarios():
    datos = _datos_regionales_sinteticos()
    ancho = pd.DataFrame({
        m: [1.0, 2.0, 3.0, 4.0] for m in cfg.METALES_INDICE
    })
    tabla = indices.tabla_fondo_geoquimico(
        ancho, alcance="moquegua", datos_regionales=datos
    )
    assert len(tabla) == len(cfg.METALES_INDICE)
    assert {"metal", "P25_local", "Corteza_mg_kg", "INGEMMET_mediana",
            "INGEMMET_n", "INGEMMET_pct_censurado"} <= set(tabla.columns)
    fila_as = tabla.set_index("metal").loc["Arsénico"]
    assert fila_as["INGEMMET_mediana"] == pytest.approx(25.0)
    assert fila_as["INGEMMET_n"] == 4
    fila_hg = tabla.set_index("metal").loc["Mercurio"]
    assert fila_hg["INGEMMET_pct_censurado"] == pytest.approx(25.0)


def test_sensibilidad_fondo_incluye_escenario_ingemmet():
    datos = _datos_regionales_sinteticos()
    ancho = pd.DataFrame({
        m: [10.0, 20.0, 30.0, 40.0] for m in cfg.METALES_INDICE
    })
    resumen = indices.sensibilidad_fondo(
        ancho, alcance="moquegua", datos_regionales=datos
    )
    assert "INGEMMET_mediana" in set(resumen["escenario"])
    fila = resumen.set_index("escenario").loc["INGEMMET_mediana"]
    assert np.isfinite(fila["mediana_PLI"])
    assert 0 <= fila["pct_PLI_mayor_1"] <= 100
    assert np.isfinite(fila["spearman_vs_P25"])


def test_sensibilidad_fondo_omite_ingemmet_sin_datos(monkeypatch):
    monkeypatch.setattr(indices, "fondo_regional_ingemmet", lambda *a, **k: pd.Series(dtype=float))
    ancho = pd.DataFrame({
        m: [10.0, 20.0, 30.0, 40.0] for m in cfg.METALES_INDICE
    })
    resumen = indices.sensibilidad_fondo(ancho, alcance="moquegua")
    assert "INGEMMET_mediana" not in set(resumen["escenario"])
    assert "P25" in set(resumen["escenario"])
