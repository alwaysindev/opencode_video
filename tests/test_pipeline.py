"""Tests para el pipeline de ventas."""

import pandas as pd
import pytest
from src.pipeline import cargar_datos, limpiar_datos, preparar_features


@pytest.fixture
def df_raw():
    return cargar_datos()


@pytest.fixture
def df_limpio(df_raw):
    return limpiar_datos(df_raw)


class TestCargarDatos:
    def test_devuelve_dataframe(self, df_raw):
        assert isinstance(df_raw, pd.DataFrame)

    def test_columnas_esperadas(self, df_raw):
        esperadas = {"fecha", "producto", "categoria", "unidades",
                     "precio_unitario", "coste_unitario", "region", "canal"}
        assert esperadas.issubset(set(df_raw.columns))

    def test_no_esta_vacio(self, df_raw):
        assert len(df_raw) > 0


class TestLimpiarDatos:
    def test_sin_nulos_en_unidades(self, df_limpio):
        assert df_limpio["unidades"].isna().sum() == 0

    def test_sin_nulos_en_precio(self, df_limpio):
        assert df_limpio["precio_unitario"].isna().sum() == 0

    def test_columna_ingresos_creada(self, df_limpio):
        assert "ingresos" in df_limpio.columns

    def test_ingresos_positivos(self, df_limpio):
        assert (df_limpio["ingresos"] >= 0).all()

    def test_columna_margen_creada(self, df_limpio):
        assert "margen" in df_limpio.columns


class TestPrepararFeatures:
    def test_shape_X(self, df_limpio):
        X, y = preparar_features(df_limpio)
        assert X.shape[0] == len(df_limpio)
        assert X.shape[1] == 7

    def test_sin_nulos_en_X(self, df_limpio):
        X, _ = preparar_features(df_limpio)
        assert X.isna().sum().sum() == 0

    def test_y_es_series(self, df_limpio):
        _, y = preparar_features(df_limpio)
        assert isinstance(y, pd.Series)
