"""Pantalla 01: Panorama (PR 2).

Responsable: Ismael Alexander Hidalgo Aguilando.
Rama: feat/panorama-ranking
Requerimientos: RF-03, RF-04, RF-07, RF-09, RF-16 y gráficas G1 y G2.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from comun import (ALTO_PRINCIPAL, MAPA_FRONTERA, MAPA_OCEANO, MAPA_TIERRA, SISTEMA, boton_ir, colores_nivel,
                   encabezado, estilo_plotly, ir_a, paises, panel_pais, resumen, selector_pais, tabla_descarga)
from src.config import DATA_PROCESSED, NIVELES, SISTEMAS


@st.cache_data(show_spinner=False)
def mapa_globo(sistema: str) -> go.Figure:
    """Globo 3D (proyección ortográfica) con cada país del color de su nivel. La figura es
    theme-independent y está cacheada: no se reconstruye al cambiar de tema, por eso el cambio de
    tema es instantáneo. El relieve se sirve desde app/static/world_110m.json (sin internet)."""
    d = paises()
    col_p, col_n = f"puntaje_{sistema}", f"nivel_{sistema}"
    fig = px.choropleth(d, locations="iso3", color=col_n, hover_name="pais_es", custom_data=["pais"],
                        hover_data={col_p: ":.1f", "grupo": True, "iso3": False, col_n: False},
                        category_orders={col_n: NIVELES}, color_discrete_map=colores_nivel(),
                        labels={col_n: "Nivel", col_p: "Puntaje", "grupo": "Grupo"})
    # Esfera simple: sin halos, estrellas ni degradados. Océano translúcido para ver el contorno.
    fig.update_geos(projection_type="orthographic", projection_rotation=dict(lon=-100, lat=15, roll=0),
                    showcountries=True, countrycolor=MAPA_FRONTERA, countrywidth=0.4,
                    showland=True, landcolor=MAPA_TIERRA, showocean=True, oceancolor=MAPA_OCEANO,
                    showframe=False, bgcolor="rgba(0,0,0,0)", lataxis_showgrid=False, lonaxis_showgrid=False)
    fig.update_layout(height=ALTO_PRINCIPAL, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=-0.02, title=None))
    return estilo_plotly(fig)


d = paises()
r = resumen()

encabezado("Panorama", f"Prioridad climática de {len(d)} países, calculada con datos históricos de "
                       f"temperatura y de emisiones de CO₂.")

# ---- controles: buscar un país (RF-07) y exportar el informe (RF-09), agrupados arriba ----
c1, c2, c3 = st.columns([4, 1.4, 1.6], vertical_alignment="bottom")
# Acepta texto sin acentos: "japon" + Enter elige Japón (RF-07)
buscado = selector_pais("Buscar país", "pan_busca", contenedor=c1, index=None,
                        placeholder="Escribe el nombre de un país y presiona Enter")
if c2.button("Abrir ficha", icon=":material/flag:", disabled=buscado is None, width="stretch"):
    ir_a("ficha", pais_ficha=buscado)
informe = d[["pais_es", "iso3", "grupo", "puntaje_adaptacion", "nivel_adaptacion", "puntaje_mitigacion",
             "nivel_mitigacion", "I1", "I2", "I3", "I4", "I5", "I6"]].rename(columns={"pais_es": "pais"})
with c3:
    tabla_descarga(informe, "climateai_informe_prioridades.xlsx", "Exportar informe (.xlsx)", "pan_informe",
                   titulo="Informe de prioridades")

# ---- KPIs (RF-03): cuatro tarjetas del mismo tamaño; todas reservan la línea secundaria ----
emparejados = len(pd.read_csv(DATA_PROCESSED / "equivalencias_paises.csv"))
sin_par = len(pd.read_csv(DATA_PROCESSED / "sin_emparejar.csv"))
silueta = next(e["silueta_train"] for e in r["experimentos"] if e.get("experimento", "").startswith("Exp 2"))
total = len(d)
crit_ad = int((d["nivel_adaptacion"] == "Crítica").sum())
crit_mi = int((d["nivel_mitigacion"] == "Crítica").sum())
k1, k2, k3, k4 = st.columns(4)
k1.metric("Países analizados", total, border=True, delta_arrow="off", delta_color="off",
          delta=f"{100 * emparejados / (emparejados + sin_par):.0f} % emparejados",
          help=f"{emparejados} de {emparejados + sin_par} países de la fuente de temperatura se emparejaron con la "
               f"fuente de emisiones; {total} tienen los 6 indicadores completos. La lista de los que no se "
               f"emparejaron está en Datos y modelo.")
k2.metric("Críticos en adaptación", crit_ad, border=True, delta_arrow="off", delta_color="off",
          delta=f"{100 * crit_ad / total:.0f} % del total",
          help="Países con prioridad de adaptación crítica (75 o más).")
k3.metric("Críticos en mitigación", crit_mi, border=True, delta_arrow="off", delta_color="off",
          delta=f"{100 * crit_mi / total:.0f} % del total",
          help="Países con prioridad de mitigación crítica (75 o más).")
k4.metric("Grupos de países", 4, border=True, delta_arrow="off", delta_color="off",
          delta=f"silueta {silueta:.2f}",
          help="Silueta: qué tan separados quedan los grupos, de 0 a 1. La meta es 0.35 o más.")

# ---- qué prioridad se muestra: controla el mapa y la distribución ----
sistema = st.segmented_control("Prioridad que se muestra", list(SISTEMAS), format_func=SISTEMA.get,
                               default="adaptacion", key="pan_sistema", required=True)
col_p, col_n = f"puntaje_{sistema}", f"nivel_{sistema}"
cn = colores_nivel()

# ---- resultado principal: globo (G1) a la izquierda, país/ distribución a la derecha ----
izq, der = st.columns([3, 2], gap="large")

with izq:
    st.markdown("**Mapa de prioridad** — arrastra para girar, usa la rueda para acercar")
    evento = st.plotly_chart(mapa_globo(sistema), key="g1", on_select="rerun", selection_mode="points",
                             config={"topojsonURL": "app/static/", "scrollZoom": True})   # relieve local
    st.caption("En gris, territorios sin datos suficientes. Da clic en un país para ver su panel.")

# País a mostrar en el panel: el que se elija en el mapa (RF-16) o, si no, el del buscador. Así el
# panel siempre es alcanzable, aunque el clic del mapa no dispare en algún navegador.
puntos = evento.selection.points if evento and evento.selection else []
sel_pais = None
if puntos:
    pp = puntos[0]
    sel_pais = (pp.get("customdata") or [None])[0]
    if sel_pais is None and pp.get("location"):
        fila = d.loc[d["iso3"] == pp["location"], "pais"]
        sel_pais = fila.iloc[0] if len(fila) else None
if sel_pais is None:
    sel_pais = buscado

with der:
    if sel_pais:
        st.markdown("**País seleccionado**")
        panel_pais(sel_pais, key="pan_panel")   # incluye el botón "Abrir ficha completa"
    st.markdown("**Distribución de países por nivel**")
    conteo = d[col_n].value_counts()
    datos = pd.DataFrame({"nivel": NIVELES, "n": [int(conteo.get(n, 0)) for n in NIVELES]})
    dist = go.Figure(go.Bar(x=datos["n"], y=datos["nivel"], orientation="h", text=datos["n"],
                            textposition="outside", marker_color=[cn[n] for n in NIVELES],
                            hovertemplate="%{y}: %{x} países<extra></extra>"))
    dist.update_layout(height=240 if sel_pais else 360, margin=dict(l=0, r=10, t=4, b=0), showlegend=False,
                       xaxis=dict(title="Países", range=[0, float(datos["n"].max()) * 1.18]),
                       yaxis=dict(title=None, categoryorder="array", categoryarray=NIVELES))
    estilo_plotly(dist)
    st.plotly_chart(dist, key="g2")
    boton_ir("Ver ranking completo", "ranking", key="pan_ranking", ranking_orden=sistema)

# ---- detalle: los 4 grupos de países (RF-03), tarjetas del mismo tamaño ----
st.subheader("Grupos de países")
grupos = r["grupos"]["grupos"]
cols = st.columns(4)
for col, (gid, g) in zip(cols, sorted(grupos.items(), key=lambda x: int(x[0]))):
    with col.container(border=True):
        st.markdown(f"<div class='card-titulo' title='{g['nombre']}'>{g['nombre']}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='card-sub'>{g['n']} países. País típico: se calienta "
                    f"{g['centroide']['I1']:.2f} °C por década y ha emitido {g['centroide']['I4']:,.2f} Gt de CO₂."
                    f"</div>", unsafe_allow_html=True)
        boton_ir("Ver grupo", "grupos", key=f"pan_grupo_{gid}", grupo_sel=int(gid))
