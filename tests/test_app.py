"""Pruebas del tablero Streamlit con AppTest (PR 4).

Responsable: Anthony Oziel Ramos López.
Rama: feat/datos-modelo-pruebas

Cada prueba abre el tablero sin navegador (streamlit.testing), entra a una pantalla y revisa
que no haya errores y que muestre lo que pide la Entrega 2 (RF-01 a RF-17).
"""
import os
import tempfile
from pathlib import Path

import pytest

# Los reportes de error de estas pruebas van a una carpeta temporal, no a data/reportes.csv
os.environ["CLIMATEAI_REPORTES"] = str(Path(tempfile.mkdtemp()) / "reportes.csv")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PANTALLAS = ["paginas/1_panorama.py", "paginas/2_ranking.py", "paginas/3_ficha.py", "paginas/4_grupos.py",
             "paginas/5_simulador.py", "paginas/6_datos_modelo.py"]


def abrir(pagina: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    if pagina:
        at.switch_page(pagina)
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("pagina", PANTALLAS)
def test_cada_pantalla_abre_sin_errores_y_con_avisos(pagina):
    at = abrir(pagina)
    assert len(at.title) == 1
    avisos = " ".join(w.value for w in at.sidebar.warning) + " ".join(i.value for i in at.sidebar.info)
    assert "1850 a 2012" in avisos and "inteligencia artificial" in avisos       # RNF-05


def test_panorama_kpis():
    at = abrir()
    kpis = {m.label: m.value for m in at.metric}
    assert kpis["Países analizados"] == "201"
    assert kpis["Grupos de países"] == "4"
    assert int(kpis["Críticos en adaptación"]) > 0


def test_simulador_carga_mexico_por_defecto():
    at = abrir("paginas/5_simulador.py")
    valores = [m.value for m in at.metric]
    assert valores[:2] == ["25.6", "84.1"]                      # RF-05 y contrato de la Entrega 2
    assert len(at.slider) == 5                                  # RF-01: I1, I3, I4, I5 e I6


def test_simulador_recalcula_al_mover_un_control():
    at = abrir("paginas/5_simulador.py")
    at.slider(key="sl_I5").set_value(10.0).run()                # RF-02: recalcular automáticamente
    assert at.metric[1].value != "84.1" or at.metric[1].delta != "sin cambios"
    assert not at.exception


def test_simulador_sin_recalculo_automatico_espera_el_boton():
    at = abrir("paginas/5_simulador.py")
    at.toggle(key="sim_auto").set_value(False).run()
    at.slider(key="sl_I1").set_value(0.55).run()
    assert any("sin calcular" in i.value for i in at.info)
    at.button[[b.label for b in at.button].index("Calcular prioridad")].click().run()
    assert not any("sin calcular" in i.value for i in at.info)


def test_simulador_entrada_invalida_muestra_advertencia():
    at = abrir("paginas/5_simulador.py")
    caja = next(t for t in at.text_input if t.label == "I4")
    caja.set_value("mil")
    next(b for b in at.button if b.label == "Probar entrada").click().run()
    assert any("no válida" in w.value for w in at.warning)      # RF-14
    assert at.metric[0].value == "25.6"                         # conserva el último resultado válido


def test_ranking_busqueda_sin_acentos_y_sin_coincidencias():
    at = abrir("paginas/2_ranking.py")
    at.text_input(key="rk_busca").set_value("mexico").run()     # RF-07
    assert "(1 país)" in " ".join(m.value for m in at.markdown)
    at.text_input(key="rk_busca").set_value("zzzz").run()
    assert any("Sin coincidencias" in i.value for i in at.info)


def test_grupos_permite_explorar_otro_k():
    at = abrir("paginas/4_grupos.py")
    at.segmented_control(key="gr_k").set_value(5).run()         # RF-12
    assert not at.exception
    assert any("Exploración con k = 5" in i.value for i in at.info)


def test_ficha_muestra_mexico_y_sus_indicadores():
    at = abrir("paginas/3_ficha.py")
    assert at.selectbox(key="fi_pais").value == "Mexico"
    assert len(at.dataframe) >= 1


def test_reportar_un_error_guarda_el_reporte():
    at = abrir()
    at.sidebar.text_area[0].set_value("El mapa no carga")
    next(b for b in at.sidebar.button if b.label == "Enviar reporte").click().run()
    archivo = Path(os.environ["CLIMATEAI_REPORTES"])
    assert archivo.exists() and "El mapa no carga" in archivo.read_text(encoding="utf-8")


# ---------------------------------------------------------------- correcciones del 30/11/2026
def _comun():
    import sys
    sys.path.insert(0, str(APP.parent))
    import comun
    return comun


@pytest.mark.parametrize("texto, esperado", [("japon", "Japan"), ("MEXICO", "Mexico"), ("peru", "Peru"),
                                             ("Japón", "Japan"), ("noruega", "Norway"), ("guinea", "Guinea"),
                                             ("canad", "Canada"), ("zzzz", None), ("", None)])
def test_busqueda_de_pais_sin_acentos(texto, esperado):
    assert _comun().buscar_pais(texto) == esperado                  # RF-07


def test_selector_cambia_el_texto_escrito_por_el_pais():
    from unittest import mock
    comun = _comun()
    estado = {"pan_busca": "japon"}
    with mock.patch.object(comun.st, "session_state", estado):
        comun._resolver_pais("pan_busca", None)
        assert estado["pan_busca"] == "Japan"                       # "japon" + Enter elige Japón
        estado["fi_pais"] = "zzzz"
        comun._resolver_pais("fi_pais", "Mexico")
        assert estado["fi_pais"] == "Mexico" and estado["fi_pais_aviso"] == "zzzz"   # sin coincidencias: avisa


def test_simulador_ejemplo_sincroniza_el_selector():
    at = abrir("paginas/5_simulador.py")
    assert at.selectbox(key="sim_sel").value == "Mexico"
    at.selectbox(key="sim_sel").set_value("Norway").run()
    assert "Noruega" in " ".join(m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Ejemplo: México").click().run()
    assert at.selectbox(key="sim_sel").value == "Mexico"            # antes se quedaba en "Noruega"
    assert "México" in " ".join(m.value for m in at.markdown)


def test_empates_se_ordenan_por_nombre():
    import sys
    sys.path.insert(0, str(APP.parent))
    from comun import orden_ranking, paises, simple
    for col in ("puntaje_adaptacion", "puntaje_mitigacion"):
        o = orden_ranking(paises(), col)
        assert o[col].is_monotonic_decreasing
        for _, grupo in o.groupby(col, sort=False):
            nombres = grupo["pais_es"].map(simple).tolist()
            assert nombres == sorted(nombres)


def test_reporte_trae_la_pantalla_abierta():
    at = abrir("paginas/3_ficha.py")
    assert at.sidebar.selectbox[1].value == "Ficha de país"


def test_descargas_son_xlsx_con_titulo_con_acentos_y_hora_de_cancun():
    import sys
    from unittest import mock
    sys.path.insert(0, str(APP.parent))
    import comun
    from openpyxl import load_workbook
    from io import BytesIO
    guardado = {}
    with mock.patch.object(comun.st, "download_button", lambda texto, datos, **kw: guardado.update(datos=datos, **kw)):
        comun.tabla_descarga(comun.paises()[["pais_es", "puntaje_adaptacion"]].rename(columns={"pais_es": "pais"}),
                             "climateai_ranking_adaptacion.xlsx", "Exportar Excel (.xlsx)", "k",
                             titulo="Ranking de adaptación")
    assert guardado["file_name"].endswith(".xlsx")
    ws = load_workbook(BytesIO(guardado["datos"]))["Datos"]
    assert ws["A1"].value == "ClimateAI: Ranking de adaptación"
    assert "hora de Cancún" in ws["A2"].value


def test_botones_de_descarga_no_dicen_csv():
    for archivo in (APP.parent / "paginas").glob("*.py"):
        for linea in archivo.read_text(encoding="utf-8").splitlines():
            if "tabla_descarga(" in linea or '"Exportar' in linea or '"Descargar' in linea:
                assert "CSV" not in linea and ".csv\"" not in linea, linea


def test_hora_de_cancun():
    from datetime import datetime, timezone
    from src.config import ahora
    dif = datetime.now(timezone.utc).replace(tzinfo=None) - ahora().replace(tzinfo=None)
    assert round(dif.total_seconds() / 3600) == 5