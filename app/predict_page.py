"""The Predict tab: a form, input validation, and the prediction result."""
import pandas as pd
import streamlit as st

from validation import validate_inputs

YES_NO = ["Yes", "No"]
PHONE_LINES = ["Yes", "No", "No phone service"]
INTERNET_EXTRA = ["Yes", "No", "No internet service"]
