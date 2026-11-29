import streamlit as st
from NLP_TASK import articles,interactions,recommend,recommend_new_user
st.title("Personalized Content Recommender")

user_id=st.selectbox("Select a User ID",
        sorted(interactions["user_id"].unique()))
if st.button("Recommend"):
    st.subheader("User Id:"+user_id)
    st.write("TOp 5 RecommendationS systems")
    for n,(title ,score) in enumerate(recommend(user_id,interactions),start=1):
        st.write(f"{n}.{title}")
        st.wrote(f"Similarity Score:{score:.2f}")

categories=st.multiselect("New User: Pick Categories(Optional)",
    sorted(articles["category"].unique()))
if st.button("Show popular Articles"):
    st.dataframe(recommend_new_user(categories))