"""NeuroBridge Neural Lab: public EEG dataset + explicitly synthetic demo modes."""
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title='NeuroBridge | Neural Lab', page_icon='🧠', layout='wide')
st.title('🧠 NeuroBridge — Neural Signal Lab')
st.caption('A real EEG motor-imagery decoding experiment using a public dataset, with a clearly separated synthetic sandbox.')
st.warning('This is a constrained motor-imagery BCI experiment. It classifies prompted left/right hand or other motor-imagery tasks; it does not read arbitrary thoughts, decode imagined scenes, or infer free-form intentions.')

@st.cache_data(show_spinner=False)
def load_public(subject: int, classes: int):
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import LeftRightImagery, MotorImagery
    dataset = BNCI2014_001()
    paradigm = LeftRightImagery(fmin=8, fmax=32) if classes == 2 else MotorImagery(n_classes=4, fmin=8, fmax=32)
    X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])
    return np.asarray(X, dtype=np.float32) * 1e6, np.asarray(y), meta.reset_index(drop=True)

def synthetic_data(classes: int, seed: int = 7):
    """Toy signals with class-specific oscillatory patterns. Not human EEG."""
    rng = np.random.default_rng(seed)
    labels = ['left_hand', 'right_hand'] if classes == 2 else ['left_hand', 'right_hand', 'feet', 'tongue']
    n, ch, fs, seconds = 320, 8, 250, 4
    t = np.arange(fs*seconds)/fs
    X = np.zeros((n, ch, len(t)), dtype=np.float32)
    y = np.array([labels[i % classes] for i in range(n)])
    rng.shuffle(y)
    for i, lab in enumerate(y):
        base = rng.normal(0, 1.0, (ch, len(t)))
        f = {'left_hand':10, 'right_hand':20, 'feet':14, 'tongue':25}[lab]
        pattern = np.sin(2*np.pi*f*t)[None, :] * rng.uniform(.2,.8,(ch,1))
        if lab == 'left_hand': pattern[:3] *= 2.5
        elif lab == 'right_hand': pattern[3:6] *= 2.5
        elif lab == 'feet': pattern[6:8] *= 2.5
        else: pattern[1:7] *= 2.0
        X[i] = base + pattern
    return X, y

def features(X):
    # Simple log band-power features; transparent baseline for toy signals.
    from scipy.signal import butter, sosfiltfilt
    fs = 250
    bands = [(8,13),(13,30)]
    rows=[]
    for epoch in X:
        feats=[]
        for lo,hi in bands:
            sos=butter(4,[lo,hi],btype='bandpass',fs=fs,output='sos')
            z=sosfiltfilt(sos,epoch,axis=-1)
            feats.extend(np.log(np.mean(z*z,axis=-1)+1e-10))
        rows.append(feats)
    return np.asarray(rows)

mode = st.radio('Data source', ['Public human EEG dataset (recommended)', 'Synthetic sandbox (no human data)'], horizontal=True)
classes = st.selectbox('Classification task', [2,4], format_func=lambda x: '2 classes: left vs right hand imagery' if x==2 else '4 classes: left hand, right hand, feet, tongue')
if mode.startswith('Public'):
    subject = st.selectbox('Participant', list(range(1,10)), index=0)
    st.info('Dataset: BCI Competition IV 2a / BNCI2014-001. Nine participants, 22 EEG channels, 250 Hz, two sessions on different days. The dataset contains prompted motor imagery, not spontaneous thoughts.')
    if st.button('Download / load EEG and run experiment', type='primary'):
        try:
            with st.spinner('Loading public EEG data. First download can take a few minutes...'):
                X,y,meta=load_public(subject,classes)
            st.session_state['eeg_data']=(X,y,meta,subject,classes)
            st.success(f'Loaded {len(y)} labelled EEG trials for participant {subject}.')
        except Exception as e:
            st.error(f'Dataset load failed: {e}')
            st.code('python -m pip install -r requirements-neural-lab.txt')
    if 'eeg_data' in st.session_state:
        X,y,meta,subject0,classes0=st.session_state['eeg_data']
        if classes0 != classes:
            st.info('Change task and press the load button again.')
        else:
            sessions=meta['session'].astype(str).to_numpy()
            unique=list(pd.unique(sessions))
            st.write('Recording sessions:', ', '.join(unique))
            # Strict session holdout: train on first session, test on second.
            if len(unique)>=2:
                train_idx=np.where(sessions==unique[0])[0]; test_idx=np.where(sessions==unique[1])[0]
                split_note=f'Train: {unique[0]} · Test: {unique[1]} (different recording sessions)'
            else:
                st.error('The dataset metadata did not expose two recording sessions. Refusing to substitute a random split for the requested cross-session evaluation.')
                st.stop()
            if classes0==2:
                from mne.decoding import CSP
                model=make_pipeline(CSP(n_components=6,reg='ledoit_wolf',log=True),StandardScaler(),LogisticRegression(max_iter=2000))
                model.fit(X[train_idx],y[train_idx]); pred=model.predict(X[test_idx]); proba=model.predict_proba(X[test_idx])
            else:
                from mne.decoding import CSP
                model=make_pipeline(CSP(n_components=8,reg='ledoit_wolf',log=True),StandardScaler(),LogisticRegression(max_iter=2000))
                model.fit(X[train_idx],y[train_idx]); pred=model.predict(X[test_idx]); proba=model.predict_proba(X[test_idx])
            c1,c2,c3=st.columns(3)
            c1.metric('Held-out accuracy',f'{accuracy_score(y[test_idx],pred):.1%}')
            c2.metric('Balanced accuracy',f'{balanced_accuracy_score(y[test_idx],pred):.1%}')
            c3.metric('Held-out trials',len(test_idx))
            st.caption(split_note)
            st.subheader('Confusion matrix')
            labels=sorted(np.unique(y))
            cm=confusion_matrix(y[test_idx],pred,labels=labels)
            st.dataframe(pd.DataFrame(cm,index=[f'True {x}' for x in labels],columns=[f'Pred {x}' for x in labels]),use_container_width=True)
            st.subheader('Inspect a held-out EEG trial')
            k=st.slider('Test trial',0,len(test_idx)-1,0)
            ix=test_idx[k]
            st.write(f'**Actual:** {y[ix]} · **Predicted:** {pred[k]} · **Maximum predicted class probability (not independently calibrated):** {proba[k].max():.1%}')
            fig,ax=plt.subplots(figsize=(12,3))
            sig=X[ix]
            for ci in range(min(6,sig.shape[0])): ax.plot(np.arange(sig.shape[1])/250,sig[ci]+ci*150,label=f'EEG ch {ci+1}')
            ax.set_xlabel('Time (seconds)'); ax.set_ylabel('Amplitude (µV, offset for visibility)'); ax.set_title('Recorded EEG epoch — first six channels'); ax.legend(ncol=6,fontsize=8)
            st.pyplot(fig); plt.close(fig)
            st.subheader('Classification report')
            st.code(classification_report(y[test_idx],pred,zero_division=0))
            st.success('This is a held-out-session EEG motor-imagery classification result for the selected participant and task. The displayed class probability is not a calibrated safety confidence. This is not semantic thought decoding.')
else:
    st.warning('Synthetic sandbox: signals are mathematically generated with class-specific oscillations. They are useful for testing the pipeline and interface only. Accuracy here is not evidence of BCI performance.')
    if st.button('Generate synthetic signals and train decoder',type='primary'):
        X,y=synthetic_data(classes)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
        Ftr,Fte=features(Xtr),features(Xte)
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(Ftr,ytr)
        pred=model.predict(Fte)
        st.metric('Synthetic test accuracy',f'{accuracy_score(yte,pred):.1%}')
        st.dataframe(pd.DataFrame(confusion_matrix(yte,pred,labels=sorted(np.unique(y))),index=sorted(np.unique(y)),columns=sorted(np.unique(y))))
        st.code(classification_report(yte,pred,zero_division=0))
        st.caption('Synthetic-only result. Do not report as a real neural decoding result.')

st.divider()
st.subheader('What this proves — and what it does not')
st.markdown('''**It does:** load public human EEG, train a motor-imagery decoder, test on a separate recording session, show predictions and inspect recorded signals.\n\n**It does not:** decode arbitrary thoughts, imagined pictures, intentions, language, or connect a brain signal to unrestricted generative creation. That requires different datasets, hypotheses and validation.''')
st.markdown('Dataset documentation: [MOABB BNCI2014-001](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html) · [MOABB cross-session example](https://moabb.neurotechx.com/docs/auto_examples/paradigm_examples/plot_cross_session_motor_imagery.html)')
