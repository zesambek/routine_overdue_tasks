"""Combined Streamlit app for scraping and dashboard analysis."""

import streamlit as st

from overduetasks.app import render_dashboard, render_scraper


st.set_page_config(page_title="Overdue Tasks Suite", page_icon="🛠️", layout="wide")
st.title("Overdue Tasks Suite")

mode = st.sidebar.radio("Mode", ["Scrape", "Dashboard"], index=0)

if mode == "Scrape":
    st.header("Scrape Open Tasks")
    render_scraper(show_title=False)
else:
    st.header("Dashboard")
    render_dashboard(show_title=False)
