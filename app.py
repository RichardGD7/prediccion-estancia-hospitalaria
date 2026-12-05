# Aplicación del proyecto final - Reconocimiento de Patrones
# Predicción de días de estancia y ocupación proyectada por instalación
# José Ricardo Gómez Durán

import os
import base64
import numpy as np
import pandas as pd
import joblib
import altair as alt
import streamlit as st

st.set_page_config(page_title="Estancia hospitalaria", page_icon="🏥", layout="wide")

URL = "https://raw.githubusercontent.com/microsoft/r-server-hospital-length-of-stay/master/Data/LengthOfStay.csv"
REPO = "https://github.com/RichardGD7/prediccion-estancia-hospitalaria"

# Colores (los mismos de la presentación)
ACENTO = "#13806F"
ACENTO_CLARO = "#3FC1AB"
OSCURO = "#0F1C1C"
VERDE = "#2E7D4F"
AMARILLO = "#E0B13C"
ROJO = "#B83A3A"
# En el panel oscuro se usan versiones más claras para que se lean
VERDE_CLARO = "#5CC28A"
ROJO_CLARO = "#E58A8A"

# Los estilos están en un archivo aparte para que este código sea más fácil de leer
with open('estilos.css', encoding='utf-8') as archivo:
    st.markdown(f"<style>{archivo.read()}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# FUNCIONES DE APOYO
# ---------------------------------------------------------------------------
# Convierte una imagen del repositorio a texto para poder ponerla dentro del HTML
def imagen_html(ruta):
    with open(ruta, 'rb') as archivo:
        return "data:image/png;base64," + base64.b64encode(archivo.read()).decode()


# Muestra un pedazo de HTML
def html(codigo):
    st.markdown(codigo, unsafe_allow_html=True)


# Número que cuenta desde cero hasta el valor (la parte decimal se pone fija)
def numero(valor, decimales=0):
    entero = int(valor)
    texto = f"<span class='cuenta' style='--fin:{entero}'></span>"
    if decimales > 0:
        texto += f"{valor:.{decimales}f}"[-(decimales + 1):]   # por ejemplo ".4"
    return texto


# Barra horizontal que se llena (valor entre 0 y maximo) con marcas opcionales
def barra(etiqueta, valor, texto_valor, color, maximo=100, marcas=(), clara=False):
    ancho = min(valor / maximo * 100, 100)
    codigo = (f"<div class='barra-cab'><span class='l'>{etiqueta}</span>"
              f"<span class='v' style='color:{color}'>{texto_valor}</span></div>"
              f"<div class='pista{' clara' if clara else ''}'>"
              f"<div class='relleno' style='width:{ancho:.1f}%;background:{color}'></div>")
    for i, m in enumerate(marcas):
        x = m / maximo * 100
        # Si hay dos marcas, el texto de la primera va a la izquierda y el de la segunda a la derecha
        lado = '' if len(marcas) == 1 else (' izq' if i == 0 else ' der')
        codigo += f"<div class='marca' style='left:{x:.1f}%'></div><div class='marca-t{lado}' style='left:{x:.1f}%'>{m}%</div>"
    return codigo + "</div><div style='height:22px'></div>"


# Etiqueta de estado con un cuadrito de color
def estado(texto, color):
    return f"<span class='estado' style='color:{color}'><span class='p'></span>{texto}</span>"


# ---------------------------------------------------------------------------
# CARGA DE MODELOS Y DATOS
# ---------------------------------------------------------------------------
# Carga de los modelos que se guardaron en el notebook (solo se hace una vez)
@st.cache_resource
def cargar_modelos():
    return joblib.load('modelos_app.joblib')


# Carga del dataset, predicción de la estancia de todos los pacientes y censo diario
@st.cache_data
def cargar_datos():
    modelos = cargar_modelos()
    df = pd.read_csv(URL)
    df['ingreso'] = pd.to_datetime(df['vdate'])
    df['alta'] = pd.to_datetime(df['discharged'])

    # Mismo preprocesamiento del notebook
    datos = df.copy()
    datos['rcount'] = datos['rcount'].replace('5+', '5').astype(int)
    datos = pd.get_dummies(datos, columns=['facid'], dtype=int)

    # Días predichos por el modelo (redondeados porque los días reales son enteros)
    df['pred'] = modelos['regresion'].predict(datos[modelos['variables']]).round()

    # Censo diario de cada instalación
    dias = pd.date_range('2012-09-01', '2012-12-31')
    censo = pd.DataFrame(index=dias)
    for f in ['A', 'B', 'C', 'D', 'E']:
        pacientes_f = df[df['facid'] == f]
        cuenta = []
        for dia in dias:
            internados = (pacientes_f['ingreso'] <= dia) & (pacientes_f['alta'] > dia)
            cuenta.append(internados.sum())
        censo[f] = cuenta
    return df, censo


modelos = cargar_modelos()
capacidades = modelos['capacidad']

# ---------------------------------------------------------------------------
# BARRA SUPERIOR, FRANJA Y PORTADA
# ---------------------------------------------------------------------------
# Logos (si no están en la carpeta img, por ejemplo al correrla desde Colab, no se muestran)
logos = ""
if os.path.exists('img/cucei.png') and os.path.exists('img/udg.png'):
    logos = (f"<div class='logos'><img src='{imagen_html('img/cucei.png')}' alt='Logo de CUCEI'><span class='sep'></span>"
             f"<img src='{imagen_html('img/udg.png')}' alt='Escudo de la UdeG'></div>")

html(f"""
<div class="barra-sup aparece">
  <div class="izq">
    {logos}
    <span class="nombre">Estancia hospitalaria</span>
    <span class="etiqueta-borde">Proyecto final</span>
  </div>
  <a class="btn btn-fantasma" href="{REPO}" target="_blank">Código en GitHub <span class="flecha">→</span></a>
</div>
""")

# Franja que se desplaza con datos que vienen del archivo de modelos
elementos = [f"Random forest · {len(modelos['variables'])} variables",
             "Semáforo: verde &lt; 95% · amarillo 95–100% · rojo &gt; 100%"]
for f in ['A', 'B', 'C', 'D', 'E']:
    elementos.append(f"Instalación {f} · capacidad {capacidades[f]:.0f} · {modelos['ingresos_dia'][f]:.0f} ingresos al día")
elementos.append("Datos: Hospital Length of Stay · Microsoft · 2012")
items = "".join(f"<div class='franja-item'><span class='p'></span>{e}</div>" for e in elementos)
html(f"<div class='franja'><div class='franja-pista'>{items}{items}</div></div>")

html(f"""
<div class="portada">
  <div class="meta aparece"><span>Reconocimiento de Patrones</span><span>Maestría en Ingeniería y Ciencia de Datos</span>
  <span>CUCEI-UdeG</span><span>José Ricardo Gómez Durán</span></div>
  <h1 class="aparece d1">Predicción de días de estancia y <span class="c">ocupación hospitalaria.</span></h1>
  <p class="sub aparece d2">Un modelo estima cuántos días se va a quedar cada paciente y, con eso, cuántas camas
  estarán ocupadas mañana en cada instalación.</p>
  <div class="indice aparece d3">
    <div><p class="n">01</p><p class="t">Predicción de un paciente</p><p class="d">{len(modelos['variables'])} datos → días, probabilidad de 7+ días y aviso de atípico.</p></div>
    <div><p class="n">02</p><p class="t">Ocupación de una instalación</p><p class="d">Internados de hoy, proyección de mañana y semáforo.</p></div>
    <div><p class="n">03</p><p class="t">Modelo</p><p class="d">Random forest entrenado con enero a agosto de 2012.</p></div>
    <div><p class="n">04</p><p class="t">Capacidad</p><p class="d">Percentil 90 del censo diario de cada instalación.</p></div>
  </div>
</div>
""")

pestana1, pestana2 = st.tabs(["Predicción de un paciente", "Ocupación de una instalación"])

# ---------------------------------------------------------------------------
# PESTAÑA 1: PREDICCIÓN DE UN PACIENTE
# ---------------------------------------------------------------------------
with pestana1:
    medianas = modelos['medianas']
    izquierda, derecha = st.columns([1.55, 1], gap="large")

    with izquierda:
        # Datos generales y condiciones
        with st.container(key="hoja1"):
            html("<div class='cabeza-hoja'><span><b>01</b> · Paciente</span><span>7 datos</span></div>")
            instalacion = st.segmented_control("Instalación", ['A', 'B', 'C', 'D', 'E'], default='A')
            rcount = st.segmented_control("Hospitalizaciones en los últimos 180 días", [0, 1, 2, 3, 4, 5], default=0,
                                          format_func=lambda x: "5+" if x == 5 else str(x))
            condiciones = st.pills("Otras condiciones del paciente",
                                   ["Recibe diálisis", "Deficiencia de hierro", "Trastorno psicológico mayor",
                                    "Desnutrición", "Trastorno de la sangre (hemo)"], selection_mode="multi")
        # Si se quita la selección de un control, se regresa al valor inicial
        instalacion = instalacion or 'A'
        rcount = rcount if rcount is not None else 0

        # Laboratorios (los valores iniciales son las medianas del entrenamiento)
        with st.container(key="hoja2"):
            html("<div class='cabeza-hoja'><span><b>02</b> · Laboratorios</span><span>Valor inicial: mediana</span></div>")
            c1, c2, c3 = st.columns(3)
            hematocrito = c1.number_input("Hematocrito", value=float(medianas['hematocrit']))
            neutrofilos = c2.number_input("Neutrófilos", value=float(medianas['neutrophils']))
            sodio = c3.number_input("Sodio", value=float(medianas['sodium']))
            glucosa = c1.number_input("Glucosa", value=float(medianas['glucose']))
            nitrogeno = c2.number_input("Nitrógeno ureico en sangre", value=float(medianas['bloodureanitro']))
            creatinina = c3.number_input("Creatinina", value=float(medianas['creatinine']))

        # Signos vitales
        with st.container(key="hoja3"):
            html("<div class='cabeza-hoja'><span><b>03</b> · Signos vitales</span><span>3 datos</span></div>")
            c1, c2, c3 = st.columns(3)
            imc = c1.number_input("Índice de masa corporal", value=float(medianas['bmi']))
            pulso = c2.number_input("Pulso", value=float(medianas['pulse']))
            respiracion = c3.number_input("Respiración", value=float(medianas['respiration']))

        predecir = st.button("Predecir", type="primary", width="stretch")

    # Se arma el paciente con las mismas 17 variables del modelo
    paciente = pd.DataFrame([{
        'rcount': rcount,
        'dialysisrenalendstage': int("Recibe diálisis" in condiciones),
        'irondef': int("Deficiencia de hierro" in condiciones),
        'psychologicaldisordermajor': int("Trastorno psicológico mayor" in condiciones),
        'malnutrition': int("Desnutrición" in condiciones),
        'hemo': int("Trastorno de la sangre (hemo)" in condiciones),
        'hematocrit': hematocrito,
        'neutrophils': neutrofilos,
        'sodium': sodio,
        'glucose': glucosa,
        'bloodureanitro': nitrogeno,
        'creatinine': creatinina,
        'bmi': imc,
        'pulse': pulso,
        'respiration': respiracion,
        'facid_D': int(instalacion == 'D'),
        'facid_E': int(instalacion == 'E'),
    }])
    paciente = paciente[modelos['variables']]

    with derecha:
        if not predecir:
            # Panel vacío mientras no se da clic en Predecir
            html(f"""
            <div class="panel">
              <p class="kicker"><b>Resultado</b> · Instalación {instalacion}</p>
              <div class="grande vacio"><span class="v">—</span><span class="u">días</span></div>
              <p class="ayuda">Captura los datos del paciente y da clic en <b>Predecir</b>. Aquí aparecen los días
              estimados, la probabilidad de una estancia larga y si el paciente es atípico.</p>
            </div>""")
        else:
            dias = modelos['regresion'].predict(paciente)[0]
            prob_larga = modelos['clasificador'].predict_proba(paciente)[0, 1]
            es_atipico = modelos['isolation'].predict(paciente)[0] == -1

            # Color de la probabilidad de estancia larga
            if prob_larga < 0.3:
                color_prob = VERDE_CLARO
            elif prob_larga < 0.5:
                color_prob = AMARILLO
            else:
                color_prob = ROJO_CLARO

            if prob_larga >= 0.5:
                fila_larga = estado("Probable", ROJO_CLARO)
            else:
                fila_larga = estado("Poco probable", VERDE_CLARO)
            if es_atipico:
                fila_atipico = estado("Atípico", AMARILLO)
                texto_atipico = "Sus datos son muy distintos a los del entrenamiento: la predicción es menos confiable."
            else:
                fila_atipico = estado("Normal", VERDE_CLARO)
                texto_atipico = "Sus datos se parecen a los pacientes con los que se entrenó el modelo."

            html(f"""
            <div class="panel aparece">
              <p class="kicker"><b>Resultado</b> · Instalación {instalacion}</p>
              <div class="grande"><span class="v">{numero(dias, 1)}</span><span class="u">días de estancia estimados</span></div>
              {barra("Probabilidad de quedarse 7 días o más", prob_larga * 100, f"{prob_larga * 100:.0f}%", color_prob, marcas=[50])}
              <div class="div"></div>
              <div class="fila"><div><p class="t">Estancia de 7 días o más</p>
                <p class="d">Según el random forest de clasificación.</p></div>{fila_larga}</div>
              <div class="fila"><div><p class="t">Perfil del paciente</p>
                <p class="d">{texto_atipico}</p></div>{fila_atipico}</div>
            </div>""")

# ---------------------------------------------------------------------------
# PESTAÑA 2: OCUPACIÓN DE UNA INSTALACIÓN
# ---------------------------------------------------------------------------
INICIO, FIN = pd.Timestamp('2012-09-15'), pd.Timestamp('2012-12-20')
if 'dia' not in st.session_state:
    st.session_state['dia'] = pd.Timestamp('2012-12-15').date()


# Botones para moverse un día antes o después
def mover_dia(pasos):
    nuevo = pd.Timestamp(st.session_state['dia']) + pd.Timedelta(days=pasos)
    st.session_state['dia'] = min(max(nuevo, INICIO), FIN).date()


with pestana2:
    df, censo = cargar_datos()

    with st.container(key="hoja4"):
        html("<div class='cabeza-hoja'><span><b>Simulación</b> · 15 sep – 20 dic 2012</span>"
             "<span>Solo se usa lo que se sabía ese día</span></div>")
        c1, c2, c3, c4 = st.columns([1.3, 1.2, 0.45, 0.45], vertical_alignment="bottom")
        f = c1.segmented_control("Instalación ", ['A', 'B', 'C', 'D', 'E'], default='A', key="instalacion2")
        c2.date_input("Día", min_value=INICIO, max_value=FIN, key="dia")
        c3.button("← Anterior", on_click=mover_dia, args=(-1,), width="stretch")
        c4.button("Siguiente →", on_click=mover_dia, args=(1,), width="stretch")
    f = f or 'A'
    t = pd.Timestamp(st.session_state['dia'])

    capacidad = capacidades[f]
    ingresos_dia = modelos['ingresos_dia'][f]
    siguen = modelos['siguen'][f]

    # Pacientes internados ese día y cuántos días llevan
    internados = df[(df['facid'] == f) & (df['ingreso'] <= t) & (df['alta'] > t)]
    dias_que_llevan = (t - internados['ingreso']).dt.days.values
    dias_restantes = internados['pred'].values - dias_que_llevan

    # Proyección de mañana (misma regla de la Entrega IV, a 1 día que es donde el error es menor):
    # internados que siguen mañana + ingresos esperados de mañana
    manana = t + pd.Timedelta(days=1)
    siguen_manana = (dias_restantes > 1).sum()
    proyeccion = siguen_manana + ingresos_dia * siguen[0]
    porcentaje = proyeccion / capacidad * 100

    # Semáforo
    if porcentaje < 95:
        semaforo, color_sem, color_banda = "Verde", VERDE, VERDE_CLARO
        titulo_rec, texto_rec = "Se pueden aceptar los ingresos programados.", "La ocupación proyectada queda por debajo del 95% de la capacidad."
    elif porcentaje <= 100:
        semaforo, color_sem, color_banda = "Amarillo", "#9A7413", AMARILLO
        titulo_rec, texto_rec = "Precaución: mañana queda cerca de la capacidad.", "Conviene revisar los ingresos programados antes de aceptarlos."
    else:
        semaforo, color_sem, color_banda = "Rojo", ROJO, ROJO_CLARO
        titulo_rec, texto_rec = "Conviene posponer los ingresos programados.", "La ocupación proyectada supera la capacidad de la instalación."

    real_manana = censo.loc[manana, f]

    # Cuatro celdas con los números del día (al pasar el mouse se ve un detalle extra)
    html(f"""
    <div class="celdas">
      <div class="celda"><span class="n">01</span><p class="k">Internados hoy</p>
        <p class="v">{numero(len(internados))}</p><p class="d">{t.strftime('%d/%m/%Y')}</p>
        <p class="extra">Pacientes que ya ingresaron y no han salido</p></div>
      <div class="celda"><span class="n">02</span><p class="k">Capacidad</p>
        <p class="v">{numero(capacidad)}</p><p class="d">Percentil 90 del censo</p>
        <p class="extra">Censo de enero a agosto de 2012</p></div>
      <div class="celda"><span class="n">03</span><p class="k">Proyección para mañana</p>
        <p class="v" style="color:{ACENTO}">{numero(proyeccion)}</p><p class="d">{siguen_manana} siguen + {ingresos_dia * siguen[0]:.0f} ingresos esperados</p>
        <p class="extra">Días restantes según el modelo</p></div>
      <div class="celda"><span class="n">04</span><p class="k">Semáforo</p>
        <p class="v" style="color:{color_sem}">{semaforo}</p><p class="d">{porcentaje:.1f}% de la capacidad</p>
        <p class="extra">Verde &lt; 95% · Amarillo 95–100% · Rojo &gt; 100%</p></div>
    </div>""")

    # Banda oscura: ocupación proyectada y recomendación
    html(f"""
    <div class="banda">
      <div>
        <p class="kicker">Ocupación proyectada para mañana · {manana.strftime('%d/%m/%Y')}</p>
        <p class="pct" style="color:{color_banda}">{numero(porcentaje, 1)}<small>%</small></p>
        {barra("De la capacidad", porcentaje, f"{proyeccion:.0f} de {capacidad:.0f}", color_banda, maximo=120, marcas=[95, 100])}
      </div>
      <div class="rec">
        {estado("Semáforo " + semaforo.lower(), color_banda)}
        <h3>{titulo_rec}</h3>
        <p>{texto_rec}</p>
      </div>
    </div>""")

    # Como es una simulación con datos históricos, se puede comparar con lo que pasó
    html(f"<p class='nota'><b>Censo real del {manana.strftime('%d/%m/%Y')}:</b> {real_manana} pacientes · "
         f"diferencia con la proyección: {proyeccion - real_manana:+.0f}</p>")

    # Gráfica interactiva: censo real de los 30 días anteriores, proyección de mañana y capacidad
    with st.container(key="hoja5"):
        html(f"<div class='cabeza-hoja'><span><b>Censo diario</b> · 30 días anteriores</span><span>Instalación {f}</span></div>")
        antes = censo.loc[t - pd.Timedelta(days=30): manana, f].reset_index()
        antes.columns = ['Fecha', 'Pacientes']
        antes['Serie'] = 'Censo real'
        punto = pd.DataFrame({'Fecha': [manana], 'Pacientes': [round(proyeccion)], 'Serie': ['Proyección para mañana']})
        linea_cap = pd.DataFrame({'Pacientes': [capacidad], 'Serie': ['Capacidad']})
        linea_dia = pd.DataFrame({'Fecha': [t]})

        colores = alt.Scale(domain=['Censo real', 'Proyección para mañana', 'Capacidad'],
                            range=[OSCURO, ACENTO, ROJO])
        tooltip = [alt.Tooltip('Fecha:T', format='%d/%m/%Y'), 'Pacientes:Q']

        censo_linea = alt.Chart(antes).mark_line(point=alt.OverlayMarkDef(size=36), strokeWidth=2).encode(
            x=alt.X('Fecha:T', title=None, axis=alt.Axis(format='%d/%m')),
            y=alt.Y('Pacientes:Q', title='Pacientes internados', scale=alt.Scale(zero=False)),
            color=alt.Color('Serie:N', scale=colores, title=None), tooltip=tooltip)
        proy_punto = alt.Chart(punto).mark_point(size=320, filled=True, stroke='white', strokeWidth=2).encode(
            x='Fecha:T', y='Pacientes:Q', color=alt.Color('Serie:N', scale=colores), tooltip=tooltip)
        cap_regla = alt.Chart(linea_cap).mark_rule(strokeDash=[6, 5], strokeWidth=1.5).encode(
            y='Pacientes:Q', color=alt.Color('Serie:N', scale=colores))
        dia_regla = alt.Chart(linea_dia).mark_rule(color='#9AA0A6', strokeDash=[2, 3]).encode(x='Fecha:T')

        grafica = (censo_linea + proy_punto + cap_regla + dia_regla).properties(height=320).configure(
            font='Geist, Arial, sans-serif').configure_legend(orient='top', labelFontSize=12, symbolSize=90).configure_axis(
            labelFontSize=11, titleFontSize=11, titleFontWeight=500, gridColor='#EEEEEC', domainColor='#D3D5D2',
            labelColor='#555B61', titleColor='#555B61').configure_view(strokeWidth=0)
        st.altair_chart(grafica, width="stretch")

html(f"""<div class="pie"><span>Proyecto final · Reconocimiento de Patrones · CUCEI-UdeG</span>
<a href="{REPO}" target="_blank">Código en GitHub →</a></div>""")
