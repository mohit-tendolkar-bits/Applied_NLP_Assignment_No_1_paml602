# Applied NLP Assignment 1

## Environment

- Python 3.14.7
- pandas 3.1.1
- numpy 2.5.4
- scikit-learn 1.10.0
- scipy 1.18.1
- matplotlib 3.10+
- seaborn 0.13.2
- NLTK 3.10.4
- emoji 2.16.0
- sentence-transformers 6.3.0
- transformers 5.27.1
- torch 2.15.0
- tf-keras (Keras compatibility package)
- ReportLab 5.1.3
- nbformat 5.11.1

## Run

1. Place `Tweets.csv` in this folder.
2. Install dependencies:
   `python -m pip install pandas numpy scikit-learn scipy matplotlib seaborn nltk emoji transformers sentence-transformers torch reportlab nbformat jupyter`
3. Install the compatibility package if your Transformers version requires it:
   `python -m pip install tf-keras`
4. Execute the notebook:
   `jupyter nbconvert --execute --to notebook --inplace Applied_NLP_Assignment_1.ipynb`

## Main deliverables

- `Applied_NLP_Assignment_1.ipynb`
- `Applied_NLP_Assignment_1_Report.pdf`
- `nlp_pipeline.py`
- `build_assignment.py`
- `README.md`
- `results/`

## Dataset and external resources

The notebook uses the Kaggle Twitter US Airline Sentiment dataset (`crowdflower/twitter-airline-sentiment`) and the licence is CC BY-NC-SA 4.0. The contextual model is `sentence-transformers/all-MiniLM-L6-v2`. Static embeddings are trained from the assignment training text using PPMI and Truncated SVD. No external code was copied; NLTK, scikit-learn, Hugging Face and ReportLab APIs are used according to their standard interfaces. AI assistants were used to help with code generation and report structure.
