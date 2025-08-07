import streamlit as st
import pandas as pd
import pickle

st.write("News Classification!")

news = st.text_area("Enter your news: ")
if st.button('Predict'):
    df = pd.DataFrame({
        'news' : [news]
    })
    st.write(df)
    dbfile = open('News_Classification.pickle', 'rb')
    model = pickle.load(dbfile)
    result = model.predict(df['news'])[0]
    st.write("Your news is related to, ", result)
