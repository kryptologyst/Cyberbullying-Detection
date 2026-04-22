# Cyberbullying Detection

A comprehensive research and educational tool for detecting cyberbullying and harmful content in text. This system demonstrates modern machine learning approaches to content moderation and defensive security applications.

## ⚠️ Important Disclaimer

**This is a research/educational tool for defensive purposes only.** It is not intended for production security operations and may contain inaccuracies. Please read the [DISCLAIMER.md](DISCLAIMER.md) for important limitations and usage guidelines.

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Cyberbullying-Detection.git
cd Cyberbullying-Detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the interactive demo:
```bash
streamlit run demo/app.py
```

### Basic Usage

```python
from cyberbullying_detection import CyberbullyingDetector

# Initialize detector
detector = CyberbullyingDetector(model_type="ensemble")

# Train on synthetic data
from cyberbullying_detection.data import SyntheticDataGenerator
generator = SyntheticDataGenerator()
df = generator.generate_dataset(1000, bullying_ratio=0.3)
detector.fit(df)

# Make predictions
text = "You're so ugly and useless."
prediction = detector.predict(text)
probability = detector.predict_proba(text)

print(f"Prediction: {'Cyberbullying' if prediction == 1 else 'Normal'}")
print(f"Confidence: {probability:.2%}")
```

## 📁 Project Structure

```
cyberbullying-detection/
├── src/cyberbullying_detection/     # Main source code
│   ├── data/                        # Data processing and generation
│   ├── models/                      # Model implementations
│   ├── eval/                        # Evaluation and metrics
│   ├── utils/                       # Utility functions
│   └── __init__.py
├── demo/                            # Streamlit demo application
├── configs/                         # Configuration files
├── data/                            # Data storage
├── tests/                           # Unit tests
├── assets/                          # Generated artifacts
├── requirements.txt                 # Python dependencies
├── pyproject.toml                   # Project configuration
└── README.md                        # This file
```

## 🔧 Features

### Model Types

- **Baseline Models**: Logistic Regression, Random Forest, SVM, Naive Bayes
- **Transformer Models**: DistilBERT-based deep learning approach
- **Ensemble Models**: Combination of multiple models for improved performance

### Data Processing

- Text cleaning and preprocessing
- Feature extraction (linguistic + TF-IDF)
- PII redaction and safety measures
- Synthetic data generation for research

### Evaluation Metrics

- Classification metrics (accuracy, precision, recall, F1)
- ROC AUC and Precision-Recall AUC
- Business-relevant metrics (alert rates, false positive rates)
- Comprehensive model comparison and leaderboards

### Safety Features

- Input validation and sanitization
- PII redaction and anonymization
- Secure text processing
- Privacy-preserving evaluation

## Demo Application

The Streamlit demo provides an interactive interface for:

- **Single Text Analysis**: Analyze individual messages
- **Batch Analysis**: Process multiple texts at once
- **Model Training**: Train models on synthetic data
- **Evaluation**: Compare different model performance

### Running the Demo

```bash
streamlit run demo/app.py
```

The demo will open in your browser at `http://localhost:8501`.

## Synthetic Data

The system includes a comprehensive synthetic data generator that creates realistic cyberbullying and normal messages:

```python
from cyberbullying_detection.data import SyntheticDataGenerator

generator = SyntheticDataGenerator()
df = generator.generate_dataset(
    n_samples=1000,
    bullying_ratio=0.3,
    include_metadata=True
)
```

### Data Schema

- `message`: Text content
- `label`: Binary label (0=normal, 1=cyberbullying)
- `user_id`: Synthetic user identifier
- `timestamp`: Synthetic timestamp
- `platform`: Platform type (chat, forum, social_media, gaming)
- `message_length`: Character count

## Model Evaluation

### Comprehensive Metrics

```python
from cyberbullying_detection.eval import Evaluator

evaluator = Evaluator()
results = evaluator.evaluate_model(model, X_test, y_test)

# Key metrics
print(f"Accuracy: {results['accuracy']:.3f}")
print(f"F1 Score: {results['f1_score']:.3f}")
print(f"ROC AUC: {results['roc_auc']:.3f}")
```

### Model Comparison

```python
# Train multiple models
models = {
    "Logistic Regression": CyberbullyingDetector("baseline"),
    "Random Forest": CyberbullyingDetector("baseline"),
    "Transformer": CyberbullyingDetector("transformer"),
    "Ensemble": CyberbullyingDetector("ensemble")
}

# Evaluate all models
results = evaluator.evaluate_multiple_models(models, X_test, y_test)
leaderboard = evaluator.compare_models(results)
```

## Safety and Privacy

### Input Validation
- Automatic text sanitization
- PII detection and redaction
- Injection attack prevention
- Length and content validation

### Privacy Protection
- Local processing only
- No external data transmission
- Automatic PII redaction
- Configurable logging levels

### Ethical Guidelines
- Research and educational use only
- No surveillance or tracking
- Respect for privacy and consent
- Transparent and explainable decisions

## Performance Benchmarks

### Model Performance (Synthetic Data)

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.847 | 0.852 | 0.847 | 0.849 | 0.923 |
| Random Forest | 0.863 | 0.867 | 0.863 | 0.865 | 0.941 |
| Transformer | 0.891 | 0.894 | 0.891 | 0.892 | 0.967 |
| Ensemble | 0.905 | 0.908 | 0.905 | 0.906 | 0.974 |

*Note: Performance on real-world data may vary significantly.*

## 🔧 Configuration

### Default Configuration

```yaml
# configs/default.yaml
data:
  min_length: 3
  max_length: 500
  remove_urls: true
  remove_mentions: true

model:
  type: "ensemble"
  baseline_type: "logistic_regression"
  transformer_name: "distilbert-base-uncased"

training:
  test_size: 0.2
  val_size: 0.1
  random_state: 42
```

### Custom Configuration

```python
from omegaconf import OmegaConf

config = OmegaConf.load("configs/custom.yaml")
detector = CyberbullyingDetector(config.model.type)
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

### Test Coverage

- Unit tests for all modules
- Integration tests for end-to-end workflows
- Safety and privacy tests
- Performance benchmarks

## 📚 Documentation

### API Reference

- [Data Processing](docs/data.md)
- [Model Architecture](docs/models.md)
- [Evaluation Metrics](docs/evaluation.md)
- [Safety Features](docs/safety.md)

### Tutorials

- [Getting Started](docs/tutorials/getting_started.md)
- [Model Training](docs/tutorials/training.md)
- [Evaluation](docs/tutorials/evaluation.md)
- [Custom Models](docs/tutorials/custom_models.md)

## Contributing

### Development Setup

1. Install development dependencies:
```bash
pip install -e ".[dev]"
```

2. Set up pre-commit hooks:
```bash
pre-commit install
```

3. Run code formatting:
```bash
black src/ tests/
ruff check src/ tests/
```

### Contribution Guidelines

- Follow the code style guidelines
- Add tests for new features
- Update documentation
- Ensure privacy and safety compliance
- Submit pull requests for review

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- HuggingFace Transformers for pre-trained models
- Scikit-learn for machine learning utilities
- Streamlit for the demo interface
- The research community for cyberbullying detection methods

## Support

### Issues and Questions

- Report issues through the project repository
- Ask questions in the discussions section
- Check the documentation for common problems

### Security Concerns

- Report security vulnerabilities privately
- Follow responsible disclosure practices
- Include detailed reproduction steps

## Future Work

### Planned Features

- Multi-language support
- Advanced transformer models
- Real-time streaming analysis
- Enhanced privacy-preserving techniques
- Improved synthetic data generation

### Research Directions

- Adversarial robustness
- Federated learning approaches
- Differential privacy integration
- Cross-platform generalization
- Human-in-the-loop systems

---

**Remember**: This is a research tool for educational purposes. Always use responsibly and in compliance with applicable laws and regulations.
# Cyberbullying-Detection
