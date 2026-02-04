"""
Penguins ML Demo - Streamlit App
A simple machine learning demo using the Palmer Penguins dataset.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Page config
st.set_page_config(
    page_title="Penguins ML Demo",
    page_icon="🐧",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    """Load the penguins dataset from seaborn."""
    df = sns.load_dataset('penguins')
    return df

# Train model
@st.cache_resource
def train_model(X_train, y_train, n_estimators, max_depth):
    """Train a Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

# Main app
def main():
    st.title("🐧 Palmer Penguins ML Classifier")
    st.markdown("""
    This demo uses the **Palmer Penguins** dataset to train a Random Forest classifier
    that predicts penguin species based on physical measurements.
    """)

    # Load data
    df = load_data()

    # Sidebar for model parameters
    st.sidebar.header("Model Parameters")

    # Remove rows with missing values
    df_clean = df.dropna()

    # Feature selection
    feature_cols = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
    X = df_clean[feature_cols]
    y = df_clean['species']

    # Test size slider
    test_size = st.sidebar.slider(
        "Test Set Size",
        min_value=0.1,
        max_value=0.5,
        value=0.2,
        step=0.05,
        help="Proportion of data to use for testing"
    )

    # Random state
    random_state = st.sidebar.slider(
        "Random State",
        min_value=0,
        max_value=100,
        value=42,
        help="Random seed for reproducibility"
    )

    # Model hyperparameters
    n_estimators = st.sidebar.slider(
        "Number of Trees (n_estimators)",
        min_value=10,
        max_value=200,
        value=100,
        step=10,
        help="Number of trees in the random forest"
    )

    max_depth = st.sidebar.slider(
        "Max Tree Depth",
        min_value=2,
        max_value=20,
        value=10,
        step=1,
        help="Maximum depth of each tree"
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Train model
    model = train_model(X_train, y_train, n_estimators, max_depth)

    # Make predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Display metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Accuracy", f"{accuracy:.2%}")
    with col2:
        st.metric("Training Samples", len(X_train))
    with col3:
        st.metric("Test Samples", len(X_test))

    # Feature importance
    st.subheader("Feature Importance")
    importance = model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importance
    }).sort_values('Importance', ascending=False)

    fig_importance = px.bar(
        importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        color='Importance',
        color_continuous_scale='viridis',
        title='Which Features Matter Most?'
    )
    fig_importance.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig_importance, use_container_width=True)

    # Visualization of predictions
    st.subheader("Model Predictions on Test Set")

    results_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': y_pred,
        'Correct': y_test == y_pred
    }).reset_index(drop=True)

    # Create confusion matrix style visualization
    confusion_data = results_df.groupby(['Actual', 'Predicted']).size().reset_index(name='Count')

    fig_confusion = px.bar(
        confusion_data,
        x='Actual',
        y='Count',
        color='Predicted',
        barmode='group',
        title='Actual vs Predicted Species',
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    st.plotly_chart(fig_confusion, use_container_width=True)

    # Interactive prediction section
    st.subheader("🔮 Make Your Own Prediction")

    st.write("Adjust the values below to predict a penguin's species:")

    col1, col2 = st.columns(2)

    with col1:
        bill_length = st.slider(
            "Bill Length (mm)",
            float(df['bill_length_mm'].min()),
            float(df['bill_length_mm'].max()),
            float(df['bill_length_mm'].mean())
        )
        bill_depth = st.slider(
            "Bill Depth (mm)",
            float(df['bill_depth_mm'].min()),
            float(df['bill_depth_mm'].max()),
            float(df['bill_depth_mm'].mean())
        )

    with col2:
        flipper_length = st.slider(
            "Flipper Length (mm)",
            float(df['flipper_length_mm'].min()),
            float(df['flipper_length_mm'].max()),
            float(df['flipper_length_mm'].mean())
        )
        body_mass = st.slider(
            "Body Mass (g)",
            float(df['body_mass_g'].min()),
            float(df['body_mass_g'].max()),
            float(df['body_mass_g'].mean())
        )

    # Make prediction
    input_data = np.array([[bill_length, bill_depth, flipper_length, body_mass]])
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    species_names = model.classes_

    # Display prediction
    st.success(f"**Predicted Species:** {prediction}")

    # Show probability distribution
    prob_df = pd.DataFrame({
        'Species': species_names,
        'Probability': probabilities
    })

    fig_prob = px.bar(
        prob_df,
        x='Probability',
        y='Species',
        orientation='h',
        color='Probability',
        color_continuous_scale='RdYlGn',
        range_x=[0, 1],
        title='Prediction Confidence'
    )
    st.plotly_chart(fig_prob, use_container_width=True)

    # Data exploration section
    with st.expander("📊 Explore the Dataset"):
        st.subheader("Raw Data Sample")
        st.dataframe(df_clean.head(10), use_container_width=True)

        st.subheader("Dataset Statistics")
        st.dataframe(df_clean.describe(), use_container_width=True)

        st.subheader("Species Distribution")
        fig_species = px.pie(
            df_clean,
            names='species',
            hole=0.3,
            title='Distribution of Penguin Species'
        )
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_species, use_container_width=True)

        with col2:
            fig_island = px.pie(
                df_clean,
                names='island',
                hole=0.3,
                title='Distribution by Island'
            )
            st.plotly_chart(fig_island, use_container_width=True)

    # Model details
    with st.expander("⚙️ Model Details"):
        st.write("**Model:** Random Forest Classifier")
        st.write(f"**Hyperparameters:**")
        st.write(f"- n_estimators: {n_estimators}")
        st.write(f"- max_depth: {max_depth}")
        st.write(f"- random_state: {random_state}")
        st.write(f"**Test Size:** {test_size:.1%}")

if __name__ == "__main__":
    main()
