"""Streamlit entry point. Launch with `uv run umbra ui`."""

from __future__ import annotations

import streamlit as st

from umbra.ui import pages

st.set_page_config(page_title="Umbra", page_icon="🌘", layout="wide")

navigation = st.navigation(
    [
        st.Page(
            pages.target,
            title="Target",
            icon=":material/travel_explore:",
            url_path="target",
            default=True,
        ),
        st.Page(pages.transits, title="Transits", icon=":material/timeline:", url_path="transits"),
        st.Page(
            pages.hidden_planet,
            title="Hidden planet",
            icon=":material/visibility_off:",
            url_path="hidden-planet",
        ),
        st.Page(
            pages.playground,
            title="Simulator playground",
            icon=":material/tune:",
            url_path="playground",
        ),
        st.Page(
            pages.models_page, title="Models", icon=":material/model_training:", url_path="models"
        ),
    ]
)
navigation.run()
pages.sidebar()  # after the page, so it reflects what the page just loaded
