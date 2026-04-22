"""Streamlit demo for cyberbullying detection."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from cyberbullying_detection import CyberbullyingDetector, DataProcessor, SyntheticDataGenerator
from cyberbullying_detection.eval import Evaluator
from cyberbullying_detection.utils import setup_logging, set_seed

# Configure logging
setup_logging(level="INFO")
logger = logging.getLogger(__name__)

# Set page config
st.set_page_config(
    page_title="Cyberbullying Detection Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set seed for reproducibility
set_seed(42)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🛡️ Cyberbullying Detection Demo</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
    <strong>⚠️ DISCLAIMER:</strong> This is a research/educational demonstration for defensive purposes only. 
    It is not intended for production security operations and may contain inaccuracies. 
    This tool is designed to help identify potentially harmful content for moderation purposes.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Model selection
        model_type = st.selectbox(
            "Select Model Type",
            ["ensemble", "baseline", "transformer"],
            help="Choose the type of model to use for detection"
        )
        
        # Demo mode selection
        demo_mode = st.selectbox(
            "Demo Mode",
            ["Single Text", "Batch Analysis", "Model Training", "Evaluation"],
            help="Choose what to demonstrate"
        )
        
        # Advanced options
        with st.expander("Advanced Options"):
            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.1,
                max_value=0.9,
                value=0.5,
                step=0.05,
                help="Minimum confidence for positive classification"
            )
            
            show_explanations = st.checkbox(
                "Show Explanations",
                value=True,
                help="Display feature importance and explanations"
            )
    
    # Main content based on demo mode
    if demo_mode == "Single Text":
        single_text_demo(model_type, confidence_threshold, show_explanations)
    elif demo_mode == "Batch Analysis":
        batch_analysis_demo(model_type, confidence_threshold)
    elif demo_mode == "Model Training":
        model_training_demo()
    elif demo_mode == "Evaluation":
        evaluation_demo()

def single_text_demo(model_type: str, confidence_threshold: float, show_explanations: bool):
    """Single text analysis demo."""
    
    st.header("📝 Single Text Analysis")
    
    # Load or train model
    model = load_or_train_model(model_type)
    
    if model is None:
        st.error("Failed to load or train model. Please try again.")
        return
    
    # Text input
    st.subheader("Enter Text to Analyze")
    
    # Example texts
    example_texts = [
        "You're so ugly and useless.",
        "Great job on that project!",
        "Nobody likes you, just quit already.",
        "Thanks for your help today!",
        "You're the worst player I've ever seen.",
        "Let's work together on this task."
    ]
    
    selected_example = st.selectbox(
        "Or choose an example:",
        ["Custom text"] + example_texts
    )
    
    if selected_example == "Custom text":
        text_input = st.text_area(
            "Enter your text:",
            placeholder="Type or paste text here...",
            height=100
        )
    else:
        text_input = st.text_area(
            "Enter your text:",
            value=selected_example,
            height=100
        )
    
    # Analyze button
    if st.button("🔍 Analyze Text", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text to analyze.")
            return
        
        # Make prediction
        try:
            prediction = model.predict(text_input)
            probability = model.predict_proba(text_input)
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Prediction", "🚨 Cyberbullying" if prediction == 1 else "✅ Normal")
            
            with col2:
                st.metric("Confidence", f"{probability:.2%}")
            
            with col3:
                risk_level = "High" if probability > 0.8 else "Medium" if probability > 0.5 else "Low"
                st.metric("Risk Level", risk_level)
            
            # Detailed results
            st.subheader("📊 Detailed Analysis")
            
            if prediction == 1 and probability >= confidence_threshold:
                st.markdown("""
                <div class="warning-box">
                <strong>⚠️ Potential Cyberbullying Detected</strong><br>
                This text has been flagged as potentially harmful or abusive content.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="success-box">
                <strong>✅ Content Appears Normal</strong><br>
                This text does not appear to contain cyberbullying or harmful content.
                </div>
                """, unsafe_allow_html=True)
            
            # Show explanations if requested
            if show_explanations:
                try:
                    feature_importance = model.get_feature_importance(top_n=10)
                    if feature_importance:
                        st.subheader("🔍 Feature Importance")
                        
                        # Create feature importance plot
                        features, importances = zip(*feature_importance)
                        
                        fig = px.bar(
                            x=list(importances),
                            y=list(features),
                            orientation='h',
                            title="Top Contributing Features",
                            labels={'x': 'Importance', 'y': 'Feature'}
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not generate explanations: {e}")
            
        except Exception as e:
            st.error(f"Error during analysis: {e}")

def batch_analysis_demo(model_type: str, confidence_threshold: float):
    """Batch text analysis demo."""
    
    st.header("📊 Batch Analysis")
    
    # Load or train model
    model = load_or_train_model(model_type)
    
    if model is None:
        st.error("Failed to load or train model. Please try again.")
        return
    
    # Input options
    input_method = st.radio(
        "Choose input method:",
        ["Upload CSV file", "Enter multiple texts", "Generate sample data"]
    )
    
    if input_method == "Upload CSV file":
        uploaded_file = st.file_uploader(
            "Upload CSV file with 'message' column",
            type=['csv']
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                if 'message' not in df.columns:
                    st.error("CSV file must contain a 'message' column.")
                    return
                
                texts = df['message'].tolist()
                st.success(f"Loaded {len(texts)} messages from CSV file.")
                
            except Exception as e:
                st.error(f"Error reading CSV file: {e}")
                return
    
    elif input_method == "Enter multiple texts":
        text_input = st.text_area(
            "Enter multiple texts (one per line):",
            placeholder="Enter each text on a new line...",
            height=200
        )
        
        if text_input.strip():
            texts = [line.strip() for line in text_input.split('\n') if line.strip()]
            st.success(f"Loaded {len(texts)} messages.")
        else:
            texts = []
    
    else:  # Generate sample data
        num_samples = st.slider("Number of sample texts", 5, 50, 20)
        
        if st.button("Generate Sample Data"):
            generator = SyntheticDataGenerator()
            sample_df = generator.generate_dataset(num_samples, bullying_ratio=0.3)
            texts = sample_df['message'].tolist()
            st.success(f"Generated {len(texts)} sample messages.")
    
    # Analyze button
    if 'texts' in locals() and texts:
        if st.button("🔍 Analyze All Texts", type="primary"):
            try:
                # Make predictions
                predictions = model.predict(texts)
                probabilities = model.predict_proba(texts)
                
                # Create results DataFrame
                results_df = pd.DataFrame({
                    'text': texts,
                    'prediction': ['Cyberbullying' if p == 1 else 'Normal' for p in predictions],
                    'probability': probabilities,
                    'risk_level': ['High' if prob > 0.8 else 'Medium' if prob > 0.5 else 'Low' for prob in probabilities]
                })
                
                # Display results
                st.subheader("📋 Analysis Results")
                
                # Summary statistics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Texts", len(texts))
                
                with col2:
                    cyberbullying_count = sum(predictions)
                    st.metric("Cyberbullying Detected", cyberbullying_count)
                
                with col3:
                    avg_confidence = np.mean(probabilities)
                    st.metric("Avg Confidence", f"{avg_confidence:.2%}")
                
                with col4:
                    high_risk_count = sum(1 for p in probabilities if p > 0.8)
                    st.metric("High Risk", high_risk_count)
                
                # Results table
                st.dataframe(results_df, use_container_width=True)
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="cyberbullying_analysis_results.csv",
                    mime="text/csv"
                )
                
                # Visualization
                st.subheader("📈 Analysis Visualization")
                
                # Risk distribution
                fig1 = px.histogram(
                    results_df,
                    x='probability',
                    nbins=20,
                    title="Distribution of Risk Scores",
                    labels={'probability': 'Risk Score', 'count': 'Number of Texts'}
                )
                st.plotly_chart(fig1, use_container_width=True)
                
                # Risk level pie chart
                risk_counts = results_df['risk_level'].value_counts()
                fig2 = px.pie(
                    values=risk_counts.values,
                    names=risk_counts.index,
                    title="Risk Level Distribution"
                )
                st.plotly_chart(fig2, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during batch analysis: {e}")

def model_training_demo():
    """Model training demonstration."""
    
    st.header("🏋️ Model Training Demo")
    
    st.info("This demo shows how to train a cyberbullying detection model using synthetic data.")
    
    # Training parameters
    col1, col2 = st.columns(2)
    
    with col1:
        num_samples = st.slider("Number of training samples", 100, 2000, 500)
        bullying_ratio = st.slider("Bullying ratio", 0.1, 0.5, 0.3)
    
    with col2:
        model_type = st.selectbox("Model type", ["ensemble", "baseline", "transformer"])
        test_size = st.slider("Test set size", 0.1, 0.3, 0.2)
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            try:
                # Generate synthetic data
                generator = SyntheticDataGenerator()
                df = generator.generate_dataset(num_samples, bullying_ratio)
                
                # Split data
                processor = DataProcessor()
                train_df, val_df, test_df = processor.split_data(df, test_size=test_size)
                
                # Train model
                model = CyberbullyingDetector(model_type=model_type)
                model.fit(train_df)
                
                # Evaluate on test set
                evaluator = Evaluator()
                results = evaluator.evaluate_model(model, test_df, test_df['label'].values, "trained_model")
                
                # Display results
                st.success("Model training completed!")
                
                # Metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.3f}")
                
                with col2:
                    st.metric("Precision", f"{results['precision']:.3f}")
                
                with col3:
                    st.metric("Recall", f"{results['recall']:.3f}")
                
                with col4:
                    st.metric("F1 Score", f"{results['f1_score']:.3f}")
                
                # Confusion matrix
                st.subheader("Confusion Matrix")
                cm = results['confusion_matrix']
                
                fig = px.imshow(
                    np.array(cm['matrix']),
                    text_auto=True,
                    aspect="auto",
                    title="Confusion Matrix",
                    labels=dict(x="Predicted", y="Actual"),
                    x=['Normal', 'Cyberbullying'],
                    y=['Normal', 'Cyberbullying']
                )
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during training: {e}")

def evaluation_demo():
    """Model evaluation demonstration."""
    
    st.header("📊 Model Evaluation")
    
    st.info("This demo compares different models and shows comprehensive evaluation metrics.")
    
    if st.button("🔍 Run Evaluation", type="primary"):
        with st.spinner("Running evaluation..."):
            try:
                # Generate test data
                generator = SyntheticDataGenerator()
                test_df = generator.generate_dataset(1000, bullying_ratio=0.3)
                
                # Train multiple models
                models = {
                    "Logistic Regression": CyberbullyingDetector("baseline"),
                    "Random Forest": CyberbullyingDetector("baseline"),
                    "Transformer": CyberbullyingDetector("transformer"),
                    "Ensemble": CyberbullyingDetector("ensemble")
                }
                
                # Train all models
                for name, model in models.items():
                    model.fit(test_df)
                
                # Evaluate all models
                evaluator = Evaluator()
                results = evaluator.evaluate_multiple_models(
                    models, test_df, test_df['label'].values
                )
                
                # Create leaderboard
                leaderboard = evaluator.compare_models(results)
                
                st.success("Evaluation completed!")
                
                # Display leaderboard
                st.subheader("🏆 Model Leaderboard")
                st.dataframe(leaderboard, use_container_width=True)
                
                # Performance comparison
                st.subheader("📈 Performance Comparison")
                
                # Accuracy comparison
                fig1 = px.bar(
                    leaderboard,
                    x='model_name',
                    y='accuracy',
                    title="Accuracy Comparison",
                    labels={'model_name': 'Model', 'accuracy': 'Accuracy'}
                )
                st.plotly_chart(fig1, use_container_width=True)
                
                # F1 Score comparison
                fig2 = px.bar(
                    leaderboard,
                    x='model_name',
                    y='f1_score',
                    title="F1 Score Comparison",
                    labels={'model_name': 'Model', 'f1_score': 'F1 Score'}
                )
                st.plotly_chart(fig2, use_container_width=True)
                
                # ROC AUC comparison
                fig3 = px.bar(
                    leaderboard,
                    x='model_name',
                    y='roc_auc',
                    title="ROC AUC Comparison",
                    labels={'model_name': 'Model', 'roc_auc': 'ROC AUC'}
                )
                st.plotly_chart(fig3, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during evaluation: {e}")

@st.cache_resource
def load_or_train_model(model_type: str):
    """Load or train a model for the demo."""
    try:
        # For demo purposes, we'll train a small model
        generator = SyntheticDataGenerator()
        df = generator.generate_dataset(200, bullying_ratio=0.3)
        
        model = CyberbullyingDetector(model_type=model_type)
        model.fit(df)
        
        return model
    except Exception as e:
        logger.error(f"Error loading/training model: {e}")
        return None

if __name__ == "__main__":
    main()
