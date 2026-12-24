import streamlit as st

from churn import service


@st.cache_resource
def get_service():
    return service.load()


def load_or_stop():
    try:
        return get_service()
    except service.MissingArtifactsError as e:
        st.error(str(e))
        st.stop()
