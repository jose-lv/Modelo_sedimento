"""Pruebas de la capa de concesiones mineras (catastro) en el mapa."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import catastro, config as cfg, report


def _riesgo_mapa() -> pd.DataFrame:
    return pd.DataFrame({
        "GRID_5KM": ["74_1633", "74_1633"],
        "PUNTO_NORMALIZADO": ["p1", "p2"],
        "DISTRITO": ["Carumas", "Carumas"],
        "PLI": [2.0, 3.0],
        "RI": [1.0, 2.0],
        "nivel_pli": ["Medio", "Alto"],
        "nivel_riesgo": ["Medio", "Alto"],
        "nivel_riesgo_num": [1, 2],
        "n_metales_sobre_pel": [0, 1],
        "n_metales_sobre_isqg": [0, 1],
        "excede_pel": [False, True],
        "metal_dominante": ["Hg", "Hg"],
        "metal_dominante_normativo": ["As", "Pb"],
        "COORD_ESTE": [370000.0, 370100.0],
        "COORD_NORTE": [8165000.0, 8165100.0],
        "ANIO": [2020, 2021],
        "id_muestra": ["id-1", "id-2"],
        "TXZONA": [19, 19],
        "fecha": ["2020-01-01", "2021-01-01"],
    })


def test_categoria_y_color_estado():
    assert catastro.categoria_estado("D.M. Titulado D.L. 708") == "titulado"
    assert catastro.categoria_estado("D.M. en Trámite D.L. 708") == "tramite"
    assert catastro.categoria_estado("Cantera D.S. 037-96-EM") == "cantera_planta"
    assert catastro.categoria_estado("D.M. Exting. no Peticionable") == "extinguido"
    assert catastro.color_estado("D.M. en Trámite D.L. 708") == "#1b9e77"


def test_capa_procesada_moquegua_tiene_atributos_requeridos():
    ruta = cfg.ROOT / "data" / "processed" / "catastro_minero.json"
    if not ruta.exists():
        pytest.skip("No existe la capa procesada del catastro")
    capa = json.loads(ruta.read_text(encoding="utf-8"))
    metas = capa["meta"]
    assert metas["alcance"] == "moquegua"
    assert metas["zonas_utm"] == [19]
    assert metas["n_features"] == len(capa["features"]) >= 1000
    f = capa["features"][0]
    assert len(f) == 8
    nombre, estado, sustancia, superficie, titular, codigo, distrito, geom = f
    assert nombre and estado and sustancia in {"M", "N"}
    assert superficie is None or superficie >= 0
    assert titular is not None and codigo and distrito is not None
    assert geom and len(geom[0]) >= 3


def test_mapa_folium_incluye_concesiones_y_popup(tmp_path):
    pytest.importorskip("folium")
    capa = {
        "meta": {"sustancias": {"M": "Metálica"}, "alcance": "moquegua"},
        "features": [[
            "NIKKI 04", "D.M. Titulado D.L. 708", "M", 1000.0,
            "ANGLO AMERICAN QUELLAVECO S.A.", "010002523",
            "TORATA / CARUMAS",
            [[[-16.94, -70.60], [-16.94, -70.57], [-16.91, -70.57], [-16.91, -70.60]]],
        ]],
    }
    ruta = report.mapa_folium(
        _riesgo_mapa(), ruta=tmp_path / "mapa.html", catastro_datos=capa,
    )
    assert ruta is not None
    texto = Path(ruta).read_text(encoding="utf-8")

    assert "id='ver-catastro'" in texto
    assert "Concesiones mineras" in texto
    assert "var CATASTRO" in texto
    assert "NIKKI 04" in texto
    assert "popupConcesion" in texto
    assert "Estado legal" in texto
    assert "Sustancia" in texto
    assert "Superficie" in texto
    assert "pane-catastro" in texto
    assert "D.M. Titulado D.L. 708" in texto
