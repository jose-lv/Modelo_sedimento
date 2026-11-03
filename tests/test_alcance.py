"""Pruebas del alcance Moquegua/Perú y de la grilla con zona UTM."""
from __future__ import annotations

import pandas as pd

from src import config as cfg
from src import load, report


def _restaurar_moquegua() -> None:
    cfg.configurar_alcance("moquegua")


def test_alcance_peru_usa_subcarpetas_y_grid_con_zona():
    try:
        spec = cfg.configurar_alcance("peru")
        assert spec["nombre"] == "Perú"
        assert cfg.ALCANCE == "peru"
        assert cfg.GRID_CON_ZONA is True
        assert cfg.DATA_PROCESSED.name == "peru"
        assert cfg.DATA_INTERIM.name == "peru"
        assert cfg.REPORTS.name == "peru"
        assert cfg.MODELS_DIR.name == "peru"
        assert cfg.ZONAS_UTM == [17, 18, 19]
    finally:
        _restaurar_moquegua()


def test_alcance_moquegua_conserva_rutas_historicas():
    try:
        cfg.configurar_alcance("peru")
        cfg.configurar_alcance("moquegua")
        assert cfg.DATA_PROCESSED == cfg.ROOT / "data" / "processed"
        assert cfg.REPORTS == cfg.ROOT / "reports"
        assert cfg.GRID_CON_ZONA is False
        assert cfg.ZONAS_UTM == [19]
    finally:
        _restaurar_moquegua()


def test_filtro_departamental_peru_no_recorta():
    try:
        cfg.configurar_alcance("peru")
        df = pd.DataFrame({
            "TXUBIGEO": [
                "MOQUEGUA, ILO, ILO",
                "LORETO, MAYNAS, IQUITOS",
            ]
        })
        assert len(load.filtrar_departamento(df)) == 2
    finally:
        _restaurar_moquegua()


def test_filtro_departamental_moquegua_recorta():
    try:
        cfg.configurar_alcance("moquegua")
        df = pd.DataFrame({
            "TXUBIGEO": [
                "MOQUEGUA, ILO, ILO",
                "LORETO, MAYNAS, IQUITOS",
            ]
        })
        out = load.filtrar_departamento(df)
        assert len(out) == 1
        assert out.iloc[0]["TXUBIGEO"].startswith("MOQUEGUA")
    finally:
        _restaurar_moquegua()


def test_geometria_celda_acepta_zona_en_el_codigo():
    geom = report.geometria_celda_5km("18_74_1633")
    assert geom is not None
    assert len(geom) == 4
    lat_so, lon_so = report.utm_a_latlon(370000, 8165000, zona=18)
    assert abs(geom[0][0] - float(lat_so)) < 1e-6
    assert abs(geom[0][1] - float(lon_so)) < 1e-6


def test_mapa_combinado_incluye_boton_moquegua_peru(tmp_path):
    moq = tmp_path / "mapa_focos_moquegua.html"
    peru = tmp_path / "peru" / "mapa_focos.html"
    peru.parent.mkdir(parents=True)
    moq.write_text("moquegua", encoding="utf-8")
    peru.write_text("peru", encoding="utf-8")
    salida = tmp_path / "mapa_focos.html"

    report.mapa_combinado(
        {"moquegua": moq, "peru": peru}, salida=salida
    )
    texto = salida.read_text(encoding="utf-8")
    assert 'data-alcance="moquegua"' in texto
    assert 'data-alcance="peru"' in texto
    assert "mapa_focos_moquegua.html" in texto
    assert "peru/mapa_focos.html" in texto
