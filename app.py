"""Local-only Streamlit demo for the ABSA project."""
import os
from pathlib import Path
import streamlit as st
import pandas as pd
from helpers import parse_aspects
from inference import Predictor

st.set_page_config(page_title='Aspect Lens | ABSA',page_icon='🔍',layout='wide')
st.title('🔍 Aspect Lens')
st.subheader('One review. Multiple opinions.')
st.caption('SemEval-2014 Restaurant · BERT sentence–aspect classification · Educational prototype')
folder=Path(os.environ.get('ABSA_MODEL_DIR','model')).resolve()
@st.cache_resource
def get_model(path):
    return Predictor(path)
try:
    predictor=get_model(str(folder))
except (FileNotFoundError,ValueError,RuntimeError,OSError) as exc:
    st.error(f'Cannot load the private model: {exc}')
    st.info('Copy your Colab artifact folder into this project as model/ (see README). Restart after replacing files.')
    st.stop()

with st.sidebar:
    st.header('Model card')
    m=predictor.meta
    st.write('**Architecture:** '+m['selected_model'])
    st.write('Selected before test using internal macro-F1.')
    result=m.get('fixed_benchmark_evaluation',{}).get(m['selected_model'],{})
    if result:
        st.metric('Benchmark accuracy',f"{result['accuracy']:.2%}")
        st.metric('Benchmark macro-F1',f"{result['macro_f1']:.4f}")
        st.metric('Neutral recall',f"{result['per_class']['neutral']['recall']:.2%}")
    st.warning('Research demo only. Scores are uncalibrated; neutral and contrasting-target cases can be wrong. Not validated outside restaurant reviews.')
    st.caption('Runs locally. No review text or model weights are sent to a remote inference service.')

with st.form('review_form'):
    review=st.text_area('Review',value='The pizza was great, but service was slow.',height=120,max_chars=2000)
    targets=st.text_input('Aspects (comma-separated)',value='pizza, service')
    go=st.form_submit_button('Analyze sentiment',type='primary',use_container_width=True)
if go:
    try:
        with st.spinner('Analyzing each target…'):
            results=predictor.predict(review,parse_aspects(targets))
        st.session_state['results']=results
    except (ValueError,RuntimeError) as exc:
        st.error(str(exc));st.session_state.pop('results',None)

for item in st.session_state.get('results',[]):
    with st.container(border=True):
        sentiment=item['sentiment']
        icon={'positive':'🟢','neutral':'🟡','negative':'🔴'}[sentiment]
        st.markdown(f"### {icon} {item['aspect']} — {sentiment.title()}")
        if not item['target_present']:
            st.warning('Aspect not found verbatim in the text. Interpret this prediction cautiously.')
        cols=st.columns(3)
        for col,(label,p) in zip(cols,item['scores'].items()):
            col.metric(label.title(),f'{p:.1%}')
            col.progress(float(p))
        st.caption('Softmax model scores, not calibrated certainty.')

with st.expander('How it works & experimental results'):
    st.markdown('Tokenize the review and aspect as a pair, encode with pretrained BERT, then classify the contextual representation. All models were compared on group-disjoint internal validation; the fixed test results were reported after selection.')
    data=predictor.meta.get('fixed_benchmark_evaluation',{})
    if data:
        st.dataframe(pd.DataFrame({k:{'Accuracy':v['accuracy'],'Macro-F1':v['macro_f1']} for k,v in data.items()}).T)
    st.caption('Data: SemEval-2014 Task 4, Restaurant. The original dataset has non-commercial/no-redistribution terms; do not publish the private artifacts without permission.')
