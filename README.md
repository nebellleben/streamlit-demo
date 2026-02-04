# Penguins ML Demo - Streamlit App

A simple machine learning demo using the Palmer Penguins dataset, deployed on Streamlit Community Cloud.

## Features

- Interactive Random Forest classifier for penguin species prediction
- Adjustable model hyperparameters (number of trees, max depth, test size)
- Feature importance visualization
- Make custom predictions with interactive sliders
- Dataset exploration section with statistics and visualizations

## Dataset

Uses the **Palmer Penguins** dataset available through seaborn, containing measurements for 344 penguins across 3 species (Adelie, Gentoo, Chinstrap) from 3 islands in the Palmer Archipelago.

Features used:
- Bill length (mm)
- Bill depth (mm)
- Flipper length (mm)
- Body mass (g)

## Running Locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
streamlit run app.py
```

## Deployment to Streamlit Community Cloud

This app is ready to deploy to Streamlit Community Cloud:

1. Push this code to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click "New app"
4. Connect your GitHub account
5. Select this repository
6. Set main file path to `app.py`
7. Click "Deploy"

## Requirements

- Python 3.8+
- See `requirements.txt` for package dependencies
