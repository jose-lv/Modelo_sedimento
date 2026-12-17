"""Pruebas del filtro departamental de Moquegua."""
from __future__ import annotations

import pandas as pd

from src import load


def test_filtro_departamental_moquegua_recorta():
    df = pd.DataFrame({
        "TXUBIGEO": [
            "MOQUEGUA, ILO, ILO",
            "LORETO, MAYNAS, IQUITOS",
        ]
    })
    out = load.filtrar_departamento(df)
    assert len(out) == 1
    assert out.iloc[0]["TXUBIGEO"].startswith("MOQUEGUA")
