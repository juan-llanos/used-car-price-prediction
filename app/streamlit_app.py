"""Streamlit app: estimate the asking price of a used car or motorcycle in Colombia.

Run locally from the project root:
    streamlit run app/streamlit_app.py
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor import (SNAPSHOT_YEAR, TEST_METRICS, build_features, category_options, explain,
                       load_model, models_by_brand, predict_price)

st.set_page_config(page_title="Precio de vehículos usados", page_icon="🚗", layout="wide")

LABELS = {
    "transmission": {"automatic": "Automática", "manual": "Mecánica", "sequential": "Secuencial", "unknown": "No sé"},
    "fuel": {"gasoline": "Gasolina", "diesel": "Diésel", "hybrid": "Híbrido", "electric": "Eléctrico",
             "gas": "Gas", "unknown": "No sé"},
    "seller_type": {"private": "Particular", "dealer": "Concesionario", "unknown": "No sé"},
    "body_type": {"automoviles": "Automóvil", "camionetas": "Camioneta", "camperos": "Campero",
                  "pickups": "Pickup", "vans": "Van", "chopper": "Chopper", "ciclomotos/otros": "Ciclomotor / otro",
                  "clasicas": "Clásica", "deportivas": "Deportiva", "enduro / cross": "Enduro / cross",
                  "minimotos": "Minimoto", "scooter": "Scooter", "trabajo / calle": "Trabajo / calle",
                  "unknown": "No sé"},
    "source": {"carroya": "Carroya", "vendetunave": "Vendetunave"},
}
FEATURE_NAMES = {
    "age": "Edad", "mileage_km": "Kilometraje", "km_per_year": "Km por año", "engine_cc": "Cilindraje",
    "armored": "Blindado", "single_owner": "Único dueño", "full_equipment": "Full equipo",
    "warranty": "Garantía", "financing": "Financiación", "source": "Portal", "brand": "Marca",
    "transmission": "Transmisión", "fuel": "Combustible", "seller_type": "Vendedor",
    "department": "Departamento", "body_type": "Carrocería", "brand_model": "Marca y modelo",
}
OTHER_MODEL = "Otro / no aparece"


@st.cache_resource
def get_model(vehicle):
    pipe = load_model(vehicle)
    return pipe, category_options(pipe), models_by_brand(pipe)


def pick(label, column, options, default=None, key=None):
    """Selectbox that shows Spanish labels but returns the model's raw value."""
    names = LABELS.get(column, {})
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, key=key,
                        format_func=lambda v: names.get(v, v.title() if column == "department" else v))


def pesos(value, markdown=False):
    """Colombian format: $ 54.698.477. In markdown the sign is escaped so Streamlit doesn't read it as LaTeX."""
    sign = "\\$" if markdown else "$"
    return f"{sign} " + f"{value:,.0f}".replace(",", ".")


def decimal(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


st.title("¿Cuánto vale un vehículo usado en Colombia?")
st.caption(f"Modelo LightGBM entrenado con unos 35.000 anuncios de Carroya y Vendetunave publicados en {SNAPSHOT_YEAR}. "
           "Estima el precio de publicación, no el de cierre.")

vehicle = st.radio("Tipo de vehículo", ["cars", "motorcycles"], horizontal=True,
                   format_func={"cars": "Carro", "motorcycles": "Moto"}.get)
pipe, options, catalog = get_model(vehicle)

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Datos del vehículo")
    c1, c2 = st.columns(2)
    default_brand = "Mazda" if vehicle == "cars" else "Yamaha"
    brands = list(catalog)
    brand = c1.selectbox("Marca", brands, index=brands.index(default_brand) if default_brand in brands else 0,
                         key=f"brand_{vehicle}")
    model_options = catalog[brand] + [OTHER_MODEL]
    default_model = {"Mazda": "3", "Yamaha": "FZ"}.get(brand)
    model = c2.selectbox("Modelo", model_options, key=f"model_{vehicle}_{brand}",
                         index=model_options.index(default_model) if default_model in model_options else 0)

    c1, c2 = st.columns(2)
    model_year = c1.number_input("Año del modelo", min_value=1970, max_value=SNAPSHOT_YEAR + 1,
                                 value=2018 if vehicle == "cars" else 2021, step=1)
    mileage = c2.number_input("Kilometraje (km)", min_value=0, max_value=1_000_000,
                              value=60_000 if vehicle == "cars" else 15_000, step=1_000)

    c1, c2 = st.columns(2)
    engine_cc = c1.number_input("Cilindraje (cc), 0 si no lo sabes", min_value=0, max_value=8_000,
                                value=2_000 if vehicle == "cars" else 150, step=50)
    body_type = pick("Carrocería", "body_type", options["body_type"], key=f"body_{vehicle}",
                     default="automoviles" if vehicle == "cars" else "trabajo / calle")

    c1, c2 = st.columns(2)
    with c1:
        transmission = pick("Transmisión", "transmission", options["transmission"], key=f"tr_{vehicle}",
                            default="automatic" if vehicle == "cars" else "manual")
    with c2:
        fuel = pick("Combustible", "fuel", options["fuel"], default="gasoline", key=f"fuel_{vehicle}")

    c1, c2 = st.columns(2)
    with c1:
        department = pick("Departamento", "department", options["department"], default="antioquia",
                          key=f"dep_{vehicle}")
    with c2:
        seller_type = pick("Vendedor", "seller_type", options["seller_type"], default="private",
                           key=f"seller_{vehicle}")

    st.markdown("**El anuncio menciona…**")
    c1, c2, c3 = st.columns(3)
    single_owner = c1.checkbox("Único dueño")
    warranty = c2.checkbox("Garantía")
    financing = c3.checkbox("Financiación")
    full_equipment = c1.checkbox("Full equipo")
    armored = c2.checkbox("Blindado") if vehicle == "cars" else False

    with st.expander("Opciones avanzadas"):
        source = pick("Portal de referencia", "source", options["source"], key=f"src_{vehicle}")
        st.caption("Los precios difieren un poco entre portales; el modelo lo tiene en cuenta.")

features = build_features(
    model_year=model_year, mileage_km=mileage, brand=brand,
    model="" if model == OTHER_MODEL else model, engine_cc=engine_cc, armored=armored,
    single_owner=single_owner, full_equipment=full_equipment, warranty=warranty, financing=financing,
    source=source, transmission=transmission, fuel=fuel, seller_type=seller_type,
    department=department, body_type=body_type,
)
price = predict_price(pipe, features)
metrics = TEST_METRICS[vehicle]
band = metrics["median_ape"] / 100

with right:
    st.subheader("Precio estimado")
    st.metric("Precio de publicación", pesos(price))
    st.markdown(f"Rango típico: **{pesos(price * (1 - band), True)} – {pesos(price * (1 + band), True)}**")
    n_test = f"{metrics['n_test']:,}".replace(",", ".")
    st.caption(f"En el set de prueba ({n_test} anuncios que el modelo no vio), la mitad de las "
               f"predicciones quedó a menos de {decimal(metrics['median_ape'])} % del precio real "
               f"(error porcentual medio: {decimal(metrics['mape'], 0)} %).")
    if model == OTHER_MODEL:
        st.info("Con un modelo fuera del catálogo, la estimación pierde su variable más informativa "
                "y se apoya en la marca y las demás características. Tómala con más cautela.")

    st.subheader("¿Qué mueve este precio?")
    baseline, contrib = explain(pipe, features)
    effect = (np.exp(contrib) - 1) * 100
    chart_data = (pd.DataFrame({"feature": [FEATURE_NAMES[c] for c in effect.index], "effect": effect.values})
                  .loc[lambda d: d["effect"].abs() >= 0.5]
                  .sort_values("effect"))
    chart_data["direction"] = np.where(chart_data["effect"] > 0, "sube", "baja")
    chart = (alt.Chart(chart_data)
             .mark_bar(cornerRadiusEnd=3)
             .encode(x=alt.X("effect:Q", title="Efecto aproximado sobre el precio (%)"),
                     y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
                     color=alt.Color("direction:N", scale=alt.Scale(domain=["sube", "baja"],
                                                                    range=["#2a9d8f", "#e76f51"]), legend=None),
                     tooltip=[alt.Tooltip("feature:N", title="Variable"),
                              alt.Tooltip("effect:Q", title="Efecto (%)", format="+.1f")])
             .properties(width="container", height=max(120, 32 * len(chart_data))))
    st.altair_chart(chart)
    st.caption(f"Cada barra compara este vehículo con {'un carro' if vehicle == 'cars' else 'una moto'} promedio del "
               f"entrenamiento ({pesos(np.exp(baseline), True)}), según los valores SHAP del modelo. Los efectos se "
               "multiplican, no se suman, y variables muy relacionadas (edad, kilometraje y km por año) se reparten "
               "el crédito entre ellas.")

st.divider()
st.caption("Proyecto de portafolio · datos de anuncios públicos recolectados en 2026 · "
           "las estimaciones no reemplazan un peritaje.")
