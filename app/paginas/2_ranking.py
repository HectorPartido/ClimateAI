"""Pantalla 02: Ranking de países (PR 2).

Responsable: Ismael Alexander Hidalgo Aguilando.
Rama: feat/panorama-ranking
Requerimientos: RF-04, RF-07, RF-08, RF-09 y RF-14 (estado sin datos).

La tabla es propia (filas con st.columns) y no un st.dataframe, porque así se puede colorear la barra
de puntaje según el nivel de cada fila y poner un botón de "ver ficha" por país. Streamlit no ofrece
doble clic en tablas; el ojo (RF-08) es la acción para abrir la ficha.
"""
import math
from html import escape
from urllib.parse import quote

import streamlit as st

from comun import (SISTEMA, colores_nivel, encabezado, insignia, ir_a, orden_ranking, paises,
                   resumen, simple, tabla_descarga)
from src.config import NIVELES, SISTEMAS

POR_PAGINA = 12
RATIOS = [0.5, 0.6, 2.4, 3.0, 3.0, 1.8]   # ojo, lugar, país, adaptación, mitigación, grupo


def primera_pagina() -> None:
    st.session_state.rk_pagina = 1


d = paises()
grupos = {int(k): v["nombre"] for k, v in resumen()["grupos"]["grupos"].items()}

# Valores que llegan desde otras pantallas (Panorama y Grupos)
if "ranking_orden" in st.session_state:
    st.session_state.rk_orden = st.session_state.pop("ranking_orden")
if "ranking_grupo" in st.session_state:
    st.session_state.rk_grupos = [st.session_state.pop("ranking_grupo")]
    st.session_state.rk_pagina = 1
st.session_state.setdefault("rk_orden", "adaptacion")
st.session_state.setdefault("rk_niveles", [])
st.session_state.setdefault("rk_grupos", [])

encabezado("Ranking de países", "Ordena y filtra los países por su prioridad de adaptación o de mitigación. "
                                "Usa el ojo de cada fila para abrir la ficha del país.")

# ---- filtros, agrupados arriba (siempre en el mismo lugar) ----
c1, c2 = st.columns([2, 3], vertical_alignment="bottom")
orden = c1.segmented_control("Prioridad a mostrar", list(SISTEMAS), format_func=SISTEMA.get, key="rk_orden",
                             on_change=primera_pagina, required=True, persist_state="session")
busca = c2.text_input("Buscar país", key="rk_busca", on_change=primera_pagina, placeholder="Ej. México",
                      persist_state="session")
c3, c4 = st.columns([2, 3], vertical_alignment="bottom")
niveles = c3.pills("Nivel (sin elegir = todos)", NIVELES, selection_mode="multi", key="rk_niveles",
                   on_change=primera_pagina, persist_state="session")
sel_grupos = c4.multiselect("Grupo", sorted(grupos), format_func=grupos.get, key="rk_grupos",
                            on_change=primera_pagina, persist_state="session", placeholder="Todos los grupos")

col_p, col_n = f"puntaje_{orden}", f"nivel_{orden}"
f = d[d[col_n].isin(niveles or NIVELES) & d["grupo_id"].isin(sel_grupos or grupos)].copy()
f = orden_ranking(f, col_p)                     # empates: por nombre (A a Z), siempre en el mismo orden
f.insert(0, "Lugar", range(1, len(f) + 1))
if busca.strip():                                              # RF-07: búsqueda sin acentos ni mayúsculas
    clave = simple(busca.strip())
    f = f[f["pais_es"].map(simple).str.contains(clave, regex=False) | f["pais"].map(simple).str.contains(clave, regex=False)]

tabla = f[["Lugar", "pais", "pais_es", "puntaje_adaptacion", "nivel_adaptacion", "puntaje_mitigacion",
           "nivel_mitigacion", "grupo", "I4", "I5", "I6"]]

if tabla.empty:                                                  # RF-14: estado sin datos
    st.info("Sin coincidencias: ningún país cumple con la búsqueda y los filtros elegidos.", icon=":material/search_off:")
    st.stop()

paginas = math.ceil(len(tabla) / POR_PAGINA)
st.session_state.setdefault("rk_pagina", 1)
if st.session_state.rk_pagina > paginas:
    st.session_state.rk_pagina = 1
pagina = st.session_state.rk_pagina
vista = tabla.iloc[(pagina - 1) * POR_PAGINA: pagina * POR_PAGINA]

cn = colores_nivel()
# Icono de ojo (SVG, usa currentColor para seguir el color del tema)
OJO = ('<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
       'stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>'
       '<circle cx="12" cy="12" r="3"/></svg>')


def celda_barra(puntaje: float, nivel: str) -> str:
    """Barra de puntaje coloreada por nivel, con el número (mono) y el chip de nivel al lado."""
    return (f"<div class='rk-cell'><div class='rk-bar'>"
            f"<div class='rk-fill' style='width:{max(puntaje, 1):.0f}%;background:{cn[nivel]}'></div></div>"
            f"<span class='rk-num'>{puntaje:.1f}</span>{insignia(nivel)}</div>")


def fila_html(row) -> str:
    """Una fila de la tabla. El ojo y el nombre enlazan a la ficha (?pais=...) (RF-08)."""
    href = "ficha?pais=" + quote(str(row["pais"]))
    es, grupo = escape(str(row["pais_es"]), quote=True), escape(str(row["grupo"]), quote=True)
    return (
        "<tr class='rk-tr'>"
        f"<td class='rk-td rk-td-ojo'><a class='rk-ojo' href='{href}' target='_self' title='Abrir ficha'>{OJO}</a></td>"
        f"<td class='rk-td rk-num'>{int(row['Lugar'])}</td>"
        f"<td class='rk-td'><a class='rk-pais-link' href='{href}' target='_self' title='{es}'>{es}</a></td>"
        f"<td class='rk-td'>{celda_barra(row['puntaje_adaptacion'], row['nivel_adaptacion'])}</td>"
        f"<td class='rk-td'>{celda_barra(row['puntaje_mitigacion'], row['nivel_mitigacion'])}</td>"
        f"<td class='rk-td rk-grupo-td' title='{grupo}'>{grupo}</td>"
        "</tr>")


# ---- tabla (HTML): estructura, alineación y espaciado consistentes; el ojo/nombre abren la ficha ----
ad = "Adaptación ▾" if orden == "adaptacion" else "Adaptación"
mit = "Mitigación ▾" if orden == "mitigacion" else "Mitigación"
tabla_html = (
    "<table class='rk-tabla'>"
    "<colgroup><col style='width:6%'><col style='width:6%'><col style='width:22%'>"
    "<col style='width:23%'><col style='width:23%'><col style='width:20%'></colgroup>"
    "<thead><tr><th class='rk-th'></th><th class='rk-th'>#</th><th class='rk-th'>País</th>"
    f"<th class='rk-th'>{ad}</th><th class='rk-th'>{mit}</th><th class='rk-th'>Grupo</th></tr></thead>"
    "<tbody>" + "".join(fila_html(row) for _, row in vista.iterrows()) + "</tbody></table>")
st.markdown(tabla_html, unsafe_allow_html=True)
st.write("")

# ---- paginación y exportación (RF-09) ----
p1, p2, p3, p4 = st.columns([1.5, 2.2, 1.5, 2.8], vertical_alignment="center")
p1.button("Anterior", icon=":material/chevron_left:", disabled=pagina <= 1, key="rk_ant", width="stretch",
          on_click=lambda: st.session_state.update(rk_pagina=pagina - 1))
p2.markdown(f"<div style='text-align:center'>Página {pagina} de {paginas} "
            f"({len(tabla)} {'país' if len(tabla) == 1 else 'países'})</div>",
            unsafe_allow_html=True)
p3.button("Siguiente", icon=":material/chevron_right:", icon_position="right", disabled=pagina >= paginas,
          width="stretch", key="rk_sig", on_click=lambda: st.session_state.update(rk_pagina=pagina + 1))
with p4:                                                          # RF-09: exportar las filas filtradas
    tabla_descarga(tabla.drop(columns=["pais"]).rename(columns={"pais_es": "pais"}),
                   f"climateai_ranking_{orden}.xlsx", "Exportar Excel (.xlsx)", "rk_csv",
                   titulo=f"Ranking de {SISTEMA[orden].lower()}")
