## Las Vegas Hotel Analytics – Maria Simovska

## Project Goal
The goal of this project is to analyze TripAdvisor hotel review data for Las Vegas Strip hotels in order to better understand guest satisfaction, hotel performance, and review behavior. The project combines descriptive analytics, visualization, and predictive modeling to extract meaningful insights from the dataset.

## Dataset
The analysis is based on the LasVegasTripAdvisorReviews-Dataset.csv, which contains hotel review information such as:
-Review scores
-Helpful votes
-Traveler type and period of stay
-Hotel amenities (pool, spa, casino, free internet)
-Hotel characteristics (number of rooms, star rating)
-Reviewer location (country and continent)
-Temporal information (review month and weekday)

## Project Structure
Hotel Analytics Project/
│
├── data/
│   └── LasVegasTripAdvisorReviews-Dataset.csv
│
├── plots/
│   ├── score_distribution.png
│   ├── score_by_traveler_type.png
│   ├── rooms_by_hotel_stars.png
│   ├── member_years_vs_helpful_votes.png
│   ├── correlation_heatmap_numeric_variables.png
│   ├── actual_vs_predicted_scores.png
│   └── variable_importance_coefficients.png
│
├── report/
│   └── Hotel Analytics Report.pdf
│
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── cleaning.py
│   └── main.py
│
├── Part1_Basic_Exploration.ipynb
├── Part2_Business_Questions.ipynb
├── Part3_Forecasting.ipynb
├── requirements.txt
└── README.md

## Analysis Overview
The project is organized into three main analytical parts:

1. Basic Exploration
Initial exploration of the dataset, including summary statistics, distributions of review scores, and an overview of hotel and reviewer characteristics.

2. Hotel Performance & Business Insights
-This section focuses on:
-Top and bottom hotels by average review score
-Review patterns across traveler types and continents
-Geographic analysis of reviewer origins
-Analysis of hotel amenities
-Visual storytelling using plots saved in the plots/ folder
-Relationship exploration between key variables

3. Hotel Score Prediction
A linear regression model is trained to predict hotel review scores using numeric and binary features. This section includes:
-Train/test split and model performance metrics (R-squared and MSE)
-Interpretation of model coefficients (variable importance)
-A scatter plot comparing actual vs. predicted scores

## How to Run the Program:
1.Ensure Python is installed.
2.Clone the GitHub repository:
git clone https://github.com/mariasimovska/Las-Vegas-Hotel-Analytics---Maria-Simovska.git

3.Navigate to the project folder:
cd Hotel-Analytics-Project

4.Install required packages:
5.Install Python libraries (pandas, numpy, matplotlib, scikit-learn).

## Run the main program:
python src/main.py

##Program Usage
When running main.py, a menu-driven interface is displayed with the following options:
1.Program information
2.Analytics (hotel performance, visual storytelling, relationship exploration)
3.Hotel score prediction
4.Help
5.Exit
Users can select menu options by entering a number from 1 to 5.

## Outputs:
-Console-based analytical summaries and interpretations
-Visualizations saved in the plots/ folder
-Model performance metrics and coefficient analysis displayed in the terminal

## Hotel Analytics Report

The final project report summarizing the key findings, visual insights, and model performance is available as a PDF:

📄 **[Hotel Analytics Report](report/Hotel%20Analytics%20Report.pdf)**