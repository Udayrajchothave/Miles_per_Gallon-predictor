# Car mileage predictor

A Streamlit app that predicts a car's fuel efficiency (mpg) from horsepower, using polynomial regression tuned with GridSearchCV.

Test results: degree 2, R² 0.639, RMSE 4.29 mpg.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

To open the notebook, also run `pip install notebook`.

## Files

- `app.py`: the web interface
- `model.py`: data loading and training
- `data/mpg.csv`: Auto MPG dataset, from the seaborn-data repository
- `polynomial_regression_gridsearch.ipynb`: step-by-step explanation

## Deploy

On Streamlit Community Cloud, connect this repository and choose `app.py` as the main file.
