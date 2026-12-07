"""CrystalMind AI - Main Application Entrypoint.

AI-Powered Crystal Structure Analysis and Material Property Prediction Platform.
Adheres strictly to the professional minimal Black-and-White scientific interface.
"""

import streamlit as st
import sys
import os

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import db_manager
from components.theme import BW_THEME_CSS
from components.sidebar import render_sidebar
from views.overview import render_overview_page
from views.material_explorer import render_material_explorer_page
from views.upload_structure import render_upload_page
from views.predictions import render_predictions_page
from views.model_comparison import render_model_comparison_page
from views.visualization import render_visualization_page
from views.dataset_explorer import render_dataset_explorer_page
from views.prediction_history import render_prediction_history_page
from views.research_analytics import render_research_analytics_page
from views.reports import render_reports_page
from views.settings import render_settings_page

# 1. Page Configuration
st.set_page_config(
    page_title="CrystalMind AI - Materials Platform",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Inject Premium B&W Theme CSS
st.markdown(BW_THEME_CSS, unsafe_allow_html=True)

# 3. Initialize SQLite DB
db_manager.init_db()

# 4. Render Sidebar and Navigation
selected_page = render_sidebar()

# 5. Route to Selected Page
PAGE_ROUTING = {
    "Overview": render_overview_page,
    "Material Explorer": render_material_explorer_page,
    "Upload Crystal Structure": render_upload_page,
    "AI Predictions": render_predictions_page,
    "Model Comparison": render_model_comparison_page,
    "Crystal Visualisation": render_visualization_page,
    "Dataset Explorer": render_dataset_explorer_page,
    "Prediction History": render_prediction_history_page,
    "Research Analytics": render_research_analytics_page,
    "Reports": render_reports_page,
    "Settings": render_settings_page,
}

page_handler = PAGE_ROUTING.get(selected_page, render_overview_page)
page_handler()
