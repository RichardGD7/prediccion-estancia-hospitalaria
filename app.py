# Aplicación del proyecto final - Reconocimiento de Patrones
# Predicción de días de estancia y ocupación proyectada por instalación
# José Ricardo Gómez Durán

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Estancia hospitalaria", layout="wide")

URL = "https://raw.githubusercontent.com/microsoft/r-server-hospital-length-of-stay/master/Data/LengthOfStay.csv"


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

st.title("Predicción de días de estancia y ocupación hospitalaria")
st.caption("Proyecto final de Reconocimiento de Patrones. Datos: Hospital Length of Stay (Microsoft), 2012.")

pestana1, pestana2 = st.tabs(["Predicción de un paciente", "Ocupación de una instalación"])

# ---------------------------------------------------------------------------
# PESTAÑA 1: PREDICCIÓN DE UN PACIENTE
# ---------------------------------------------------------------------------
with pestana1:
    st.subheader("Datos del paciente")
    medianas = modelos['medianas']

    col1, col2, col3 = st.columns(3)

    with col1:
        instalacion = st.selectbox("Instalación", ['A', 'B', 'C', 'D', 'E'])
        rcount = st.selectbox("Hospitalizaciones en los últimos 180 días", [0, 1, 2, 3, 4, 5],
                              format_func=lambda x: "5 o más" if x == 5 else str(x))
        st.write("Otras condiciones del paciente:")
        dialisis = st.checkbox("Recibe diálisis")
        hierro = st.checkbox("Deficiencia de hierro")
        psicologico = st.checkbox("Trastorno psicológico mayor")
        desnutricion = st.checkbox("Desnutrición")
        hemo = st.checkbox("Trastorno de la sangre (hemo)")

    with col2:
        st.write("Laboratorios:")
        hematocrito = st.number_input("Hematocrito", value=float(medianas['hematocrit']))
        neutrofilos = st.number_input("Neutrófilos", value=float(medianas['neutrophils']))
        sodio = st.number_input("Sodio", value=float(medianas['sodium']))
        glucosa = st.number_input("Glucosa", value=float(medianas['glucose']))
        nitrogeno = st.number_input("Nitrógeno ureico en sangre", value=float(medianas['bloodureanitro']))
        creatinina = st.number_input("Creatinina", value=float(medianas['creatinine']))

    with col3:
        st.write("Signos vitales:")
        imc = st.number_input("Índice de masa corporal", value=float(medianas['bmi']))
        pulso = st.number_input("Pulso", value=float(medianas['pulse']))
        respiracion = st.number_input("Respiración", value=float(medianas['respiration']))

    # Se arma el paciente con las mismas 17 variables del modelo
    paciente = pd.DataFrame([{
        'rcount': rcount,
        'dialysisrenalendstage': int(dialisis),
        'irondef': int(hierro),
        'psychologicaldisordermajor': int(psicologico),
        'malnutrition': int(desnutricion),
        'hemo': int(hemo),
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

    if st.button("Predecir"):
        dias = modelos['regresion'].predict(paciente)[0]
        prob_larga = modelos['clasificador'].predict_proba(paciente)[0, 1]
        es_atipico = modelos['isolation'].predict(paciente)[0] == -1

        st.subheader("Resultado")
        r1, r2 = st.columns(2)
        r1.metric("Días de estancia estimados", f"{dias:.1f}")
        r2.metric("Probabilidad de quedarse 7 días o más", f"{prob_larga * 100:.0f}%")

        if prob_larga >= 0.5:
            st.warning("Es probable que este paciente tenga una estancia larga (7 días o más).")

        if es_atipico:
            st.error("Los datos de este paciente son muy distintos a los pacientes con los que se "
                     "entrenó el modelo. La predicción puede ser menos confiable.")

# ---------------------------------------------------------------------------
# PESTAÑA 2: OCUPACIÓN DE UNA INSTALACIÓN
# ---------------------------------------------------------------------------
with pestana2:
    df, censo = cargar_datos()

    st.subheader("Ocupación proyectada")
    st.write("Se simula un día del periodo de prueba (15 de septiembre al 20 de diciembre de 2012). "
             "La app solo usa lo que se sabía ese día; el censo real se muestra para comparar.")

    c1, c2 = st.columns(2)
    f = c1.selectbox("Instalación ", ['A', 'B', 'C', 'D', 'E'])
    fecha = c2.date_input("Día", value=pd.Timestamp('2012-12-15'),
                          min_value=pd.Timestamp('2012-09-15'), max_value=pd.Timestamp('2012-12-20'))
    t = pd.Timestamp(fecha)

    capacidad = modelos['capacidad'][f]
    ingresos_dia = modelos['ingresos_dia'][f]
    siguen = modelos['siguen'][f]

    # Pacientes internados ese día y cuántos días llevan
    internados = df[(df['facid'] == f) & (df['ingreso'] <= t) & (df['alta'] > t)]
    dias_que_llevan = (t - internados['ingreso']).dt.days.values
    dias_restantes = internados['pred'].values - dias_que_llevan

    # Proyección de mañana (misma regla de la Entrega IV, a 1 día que es donde el error es menor):
    # internados que siguen mañana + ingresos esperados de mañana
    manana = t + pd.Timedelta(days=1)
    proyeccion = (dias_restantes > 1).sum() + ingresos_dia * siguen[0]
    porcentaje = proyeccion / capacidad * 100

    if porcentaje < 95:
        semaforo = "🟢 Verde"
    elif porcentaje <= 100:
        semaforo = "🟡 Amarillo"
    else:
        semaforo = "🔴 Rojo"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Internados hoy", len(internados))
    m2.metric("Capacidad", f"{capacidad:.0f}")
    m3.metric("Proyección para mañana", f"{proyeccion:.0f}  ({porcentaje:.1f}%)")
    m4.metric("Semáforo", semaforo)

    if porcentaje < 95:
        st.success("Se pueden aceptar ingresos programados.")
    elif porcentaje <= 100:
        st.warning("Precaución: la ocupación de mañana queda cerca de la capacidad.")
    else:
        st.error("Conviene posponer los ingresos programados.")

    # Como es una simulación con datos históricos, se puede comparar con lo que pasó
    st.caption(f"Censo real del {manana.date()}: {censo.loc[manana, f]} pacientes.")

    # Gráfica: censo real de los 30 días anteriores, proyección de mañana y capacidad
    antes = censo.loc[t - pd.Timedelta(days=30): manana, f]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(antes.index, antes.values, color='steelblue', label='Censo real')
    ax.plot(manana, proyeccion, 'o', color='darkorange', markersize=9, label='Proyección para mañana')
    ax.axhline(capacidad, color='red', linestyle='--', label='Capacidad')
    ax.axvline(t, color='gray', linestyle=':', label='Día elegido')
    ax.set_ylabel('Pacientes internados')
    ax.legend(loc='upper left')
    ax.grid(True)
    fig.autofmt_xdate()
    st.pyplot(fig)
