import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET = "Occupancy"

st.set_page_config(page_title="Room Occupancy Detection",layout="wide")
st.title("Smart Room Occupancy Detection")
st.caption("Academic demonstration · The model predicts presence from five environmental readings. The benchmark covers one office.")
@st.cache_resource
def load():
    return joblib.load(ROOT/"model.joblib"), joblib.load(ROOT/"scaler.joblib")
model, scaler = load()
scores = pd.read_csv(ROOT/"test_metrics.csv").set_index("Model")
winner = scores.index[0]
cases=pd.read_csv(ROOT/"test_cases.csv")
def prepare(inputs):
    return scaler.transform(inputs) if scaler is not None else inputs

labels={0:"Unoccupied",1:"Occupied"}
units=["°C","%","lux","ppm","kg/kg"]
home,single,batch,performance,examples=st.tabs(["Home","Single Prediction","Batch Prediction","Model Performance","Test Cases"])
with home:
    st.write("Estimate whether a room is occupied. The model uses temperature, relative humidity, light, CO₂ and humidity ratio. Humidity ratio represents the mass of water vapor per unit mass of dry air.")
    st.write("The three UCI files contain 20,560 readings. The stratified split uses 70% training (14,392), 15% validation (3,084), and 15% testing (3,084). Validation accuracy determines the selected model. Adjacent readings can appear in separate subsets, and the source files were used in earlier experiments.")
    st.markdown("[UCI Occupancy Detection dataset](https://archive.ics.uci.edu/dataset/357/occupancy+detection)")
with single:
    st.caption(f"Selected model: {winner}")
    sample = pd.read_csv(ROOT / "data" / "datatraining.txt")[FEATURES]
    with st.form("manual"):
        cols=st.columns(5)
        values={}
        for col,feature,unit in zip(cols,FEATURES,units):
            values[feature]=col.number_input(f"{feature} ({unit})",min_value=float(sample[feature].min()),max_value=float(sample[feature].max()),value=float(sample[feature].median()),format="%.7f")
        submit=st.form_submit_button("Predict occupancy")
    if submit:
        inputs=prepare(pd.DataFrame([values], columns=FEATURES))
        st.metric("Prediction",labels[int(model.predict(inputs)[0])])
        occupied_class = list(model.classes_).index(1)
        st.metric("Occupied probability", f"{model.predict_proba(inputs)[0, occupied_class]:.1%}")
with batch:
    upload=st.file_uploader("Upload the five sensor columns",type="csv")
    st.download_button("Download sample inputs",(ROOT/"sample_inputs.csv").read_bytes(),"sample_inputs.csv","text/csv")
    if upload is not None:
        try:
            frame=pd.read_csv(upload)
            inputs=frame[FEATURES].apply(pd.to_numeric)
            if inputs.empty or not np.isfinite(inputs).all().all():
                raise ValueError("Supply finite numeric readings in every row.")
            frame["Prediction"]=pd.Series(model.predict(prepare(inputs)),index=frame.index).map(labels)
        except (KeyError,ValueError) as exc:
            st.error(f"Check the sensor columns and values. {exc}")
        else:
            st.dataframe(frame)
            st.download_button("Download predictions",frame.to_csv(index=False),"predictions.csv","text/csv")
with performance:
    st.subheader("Training and validation comparison")
    validation = pd.read_csv(ROOT/"validation_metrics.csv").set_index("Model")
    validation = validation.rename(columns={"Accuracy": "Validation accuracy"})
    st.bar_chart(validation[["Training accuracy", "Validation accuracy"]])
    st.dataframe(validation.style.format("{:.2%}"))
    st.metric("Selected model validation accuracy", f"{scores.at[winner, 'Validation accuracy']:.2%}")
    st.subheader("Exploratory test set")
    st.caption("3,084 readings. Precision, recall and F1 refer to the occupied class.")
    st.dataframe(scores[["Accuracy", "Precision", "Recall", "F1"]].style.format("{:.2%}"))
    counts = scores.loc[winner, ["TN", "FP", "FN", "TP"]].astype(int).to_numpy().reshape(2, 2)
    st.caption("Confusion matrix · actual labels in rows, predictions in columns")
    st.dataframe(pd.DataFrame(counts, index=list(labels.values()), columns=list(labels.values())))
with examples:
    index=st.selectbox("Test example",cases.index,format_func=lambda i:f"{cases.at[i,'date']} · {labels[cases.at[i,TARGET]]}")
    example=cases.loc[[index]]
    st.dataframe(example[FEATURES])
    if st.button("Run test case"):
        prediction=int(model.predict(prepare(example[FEATURES]))[0])
        actual=int(example[TARGET].iloc[0])
        st.write(f"Actual **{labels[actual]}** · Predicted **{labels[prediction]}** · {'Correct' if prediction==actual else 'Incorrect'}")
    st.dataframe(cases.assign(Actual=cases[TARGET].map(labels),Prediction=cases.predicted.map(labels)).drop(columns=[TARGET,"predicted"]))


