# Face ID System

A comprehensive face recognition and verification system built with Python, featuring real-time face detection, identification, and verification capabilities.

## Features

- **Face Detection**: Real-time face detection using advanced computer vision techniques
- **Face Recognition**: Identify known individuals from a database of face embeddings
- **Face Verification**: Verify if two face images belong to the same person
- **Performance Metrics**: Comprehensive evaluation including accuracy, ROC curves, and latency analysis
- **GUI Interface**: User-friendly graphical interface for system interaction

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd face-id-system
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Main GUI
```bash
python main_gui.py
```

### Running Evaluation
```bash
python eval.py
```

### Running Evaluation
```bash
python eval.py
```

## Project Structure

```
face-id-system/
├── main_gui.py              # Main graphical user interface
├── eval.py                  # Evaluation and performance analysis
├── check_db.py              # Database verification utilities
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── data/                    # Face dataset and processed data
├── models/                  # Pre-trained models
├── src/                     # Source code modules
├── notebooks/               # Jupyter notebooks for analysis
└── venv/                    # Virtual environment
```

## Evaluation Results

The system provides comprehensive evaluation metrics including:
- Verification accuracy and ROC curves
- Identification performance
- Real-time processing latency
- False acceptance and rejection rates

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]
