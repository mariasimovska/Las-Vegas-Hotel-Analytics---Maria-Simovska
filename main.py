import sys
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

from src.data_loading import load_data, LoadConfig
from src.cleaning import clean_data

# Paths/constants
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "LasVegasTripAdvisorReviews-Dataset.csv"
PLOTS_DIR = PROJECT_ROOT / "plots/"

# Section 1 program info

def section_1_program_info() -> None:
    print("\n" + "=" * 70)
    print("SECTION 1 - PROGRAM INFO")
    print("=" * 70)
    print(
        "This program analyzes TripAdvisor hotel review data for Las Vegas Strip hotels to understand "
        "patterns in guest satisfaction and overall review scores. "
        "It provides hotel performance insights, summary statistics, and visualizations that highlight "
        "score distributions and differences across hotel characteristics. "
        "In addition, it explores relationships between key variables to identify potential drivers of ratings. "
        "Finally, it trains a linear regression model to predict review scores and reports model performance and variable importance."
    )
    print()


# Helper functions
def _normalize_yes_no(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def _safe_mode(series: pd.Series) -> str:
    if series is None or series.empty:
        return "N/A"
    s = series.dropna()
    if s.empty:
        return "N/A"
    return str(s.mode().iloc[0])


def _casino_label_map(values) -> dict:
    mapping = {}
    for v in values:
        s = str(v).strip().upper()
        if s in {"1", "YES", "TRUE"}:
            mapping[v] = "Casino = YES"
        elif s in {"0", "NO", "FALSE"}:
            mapping[v] = "Casino = NO"
    return mapping

def _format_counts(series: pd.Series, name: str) -> pd.DataFrame:
    return (
        series.value_counts()
              .head(3)
              .rename_axis(name)
              .reset_index(name="review_count")
    )

# Section 2  Analystics
def _normalize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def _safe_mode(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "N/A"
    return str(s.mode().iloc[0])


def _to_num01(series: pd.Series) -> pd.Series:
    s = series.copy()
    # try direct numeric
    out = pd.to_numeric(s, errors="coerce")
    if out.notna().any():
        return out

    # fallback map
    t = _normalize_text(s)
    mapped = t.map({"YES": 1, "NO": 0, "TRUE": 1, "FALSE": 0, "Y": 1, "N": 0})
    return pd.to_numeric(mapped, errors="coerce")


# Subsection: Hotel Performance Insights
def hotel_performance_insights(df: pd.DataFrame) -> None:
    print("\n" + "-" * 70)
    print("Hotel Performance Insights")
    print("-" * 70)

    # 1) Top 5 hotels by average score
    print("\n1. Top 5 hotels by average score:")
    top5_avg_score = (
        df.groupby("Hotel name")["Score"]
          .mean()
          .sort_values(ascending=False)
          .head(5)
          .reset_index(name="avg_score")
    )
    print(top5_avg_score.to_string(index=False))

    # 2) Top 10 hotels by average score from Europeans
    print("\n2. Top 10 hotels by average score from European users:")
    europe_df = df[_normalize_text(df["User continent"]) == "EUROPE"].copy()
    top10_europe_avg = (
        europe_df.groupby("Hotel name")["Score"]
                 .mean()
                 .sort_values(ascending=False)
                 .head(10)
                 .reset_index(name="avg_score")
    )
    print(top10_europe_avg.to_string(index=False))

    # 3) Bottom 5 hotels by average score with tennis court, gym, spa, and casino
    print("\n3. The 4 hotels by average score with amenities tennis court, gym, spa, and casino:")
    tennis = _to_num01(df["Tennis court"])
    gym = _to_num01(df["Gym"])
    spa = _to_num01(df["Spa"])
    casino = _to_num01(df["Casino"])

    amenities_all = df[(tennis == 1) & (gym == 1) & (spa == 1) & (casino == 1)].copy()
    if amenities_all.empty:
        print("No hotels match the condition (Tennis court=1, Gym=1, Spa=1, Casino=1).")
    else:
        bottom5_amenities = (
            amenities_all.groupby("Hotel name")["Score"]
                         .mean()
                         .sort_values(ascending=True)
                         .head(5)
                         .reset_index(name="avg_score")
        )
        print(bottom5_amenities.to_string(index=False))

    # 4) Top 10 hotels by reviews
    print("\n4. Top 10 hotels by reviews:")
    top10_by_reviews = (
        df.groupby("Hotel name")
          .size()
          .sort_values(ascending=False)
          .head(10)
          .reset_index(name="review_count")
    )
    print(top10_by_reviews.to_string(index=False))

    #Top 3 user countries per hotel for the top 10 hotels by reviews
    print("\nTop 3 user countries per hotel for the Top 10 hotels by reviews:")
    top10_hotels_list = top10_by_reviews["Hotel name"].tolist()

    hotel_country_counts = (
        df[df["Hotel name"].isin(top10_hotels_list)]
          .groupby(["Hotel name", "User country"])
          .size()
          .reset_index(name="reviews")
          .sort_values(["Hotel name", "reviews"], ascending=[True, False])
    )

    for hotel in top10_hotels_list:
        sub = hotel_country_counts[hotel_country_counts["Hotel name"] == hotel].head(3)
        print(f"\n{hotel}")
        print(sub[["User country", "reviews"]].to_string(index=False))

    # 5) Continent with most reviews
    print("\n5.Analystics for reviews, score, and helpful votes:")
    print("\n5a. Continent with most reviews:")
    reviews_by_continent = (
        df.groupby("User continent")
          .size()
          .sort_values(ascending=False)
          .reset_index(name="review_count")
    )
    if reviews_by_continent.empty:
        print("No continent information available.")
    else:
        top_cont = reviews_by_continent.iloc[0]
        print(f"Continent with most reviews: {top_cont['User continent']}")
        print(f"Review count: {int(top_cont['review_count'])}")

    # 5b avg score & average helpful votes per continent
    print("\n5b. Average Score and average Helpful vote per continent:")
    continent_avgs = (
        df.groupby("User continent", as_index=False)
          .agg(
              avg_score=("Score", "mean"),
              avg_helpful_votes=("Helpful votes", "mean")
          )
    )
    print(continent_avgs.to_string(index=False))

    # Top 3 continent by average score
    print("\nTop 3 continents by average Score:")
    top3_score = continent_avgs.sort_values("avg_score", ascending=False).head(3).reset_index(drop=True)
    print(top3_score[["User continent", "avg_score"]].to_string(index=False))

    # Top 3 continent by average helpful votes
    print("\nTop 3 continents by average Helpful votes:")
    top3_helpful = continent_avgs.sort_values("avg_helpful_votes", ascending=False).head(3).reset_index(drop=True)
    print(top3_helpful[["User continent", "avg_helpful_votes"]].to_string(index=False))

    # 6a) Top 3 countries where Free internet is NOT available
    print("\n6. Analytics across hotels with no free internet.")
    print("\n6a. Top 3 user countries for hotels with no free internet:")
    free_internet_num = _to_num01(df["Free internet"])
    no_internet_df = df[free_internet_num == 0].copy()

    if no_internet_df.empty:
        print("No rows found where Free internet == 0 in the current cleaned dataset.")
    else:
        top3_countries_no_internet = (
            no_internet_df["User country"]
            .value_counts()
            .head(3)
            .rename_axis("User country")
            .reset_index(name="no_internet_review_count")
        )
        print(top3_countries_no_internet.to_string(index=False))

    # 6b) Hotels with highest average helpful votes with no free net
    print("\n6b. Hotels with no free internet with highest average Helpful votes (only one result):")
    if no_internet_df.empty:
        print("No rows available for this analysis because Free internet == 0 subgroup is empty.")
    else:
        top_hotels_no_internet_helpful = (
            no_internet_df.groupby("Hotel name")["Helpful votes"]
            .mean()
            .sort_values(ascending=False)
            .head(3)
            .reset_index(name="avg_helpful_votes")
        )
        print(top_hotels_no_internet_helpful.to_string(index=False))

    # 7) Top 5 hotels by rooms 
    print("\n7. Top 5 hotels with 4 stars or more, average score 4 or more, free internet, gym, and pool:")
    hotel_summary = (
        df.groupby("Hotel name", as_index=False)
          .agg(
              rooms=("Nr. rooms", "max"),
              stars=("Hotel stars", "max"),
              avg_score=("Score", "mean"),
              review_count=("Score", "size"),
          )
    )
    top5_rooms_stars = (
        hotel_summary.sort_values(["stars", "rooms"], ascending=[False, False])
                     .head(5)
                     .reset_index(drop=True)
    )
    print(top5_rooms_stars.to_string(index=False))

    # 8a) Top 3 review months
    print("\n8a. Top 3 review months:")
    top3_review_months = (
        df.groupby("Review month")
          .size()
          .sort_values(ascending=False)
          .head(3)
          .reset_index(name="review_count")
    )
    print(top3_review_months.to_string(index=False))

    # 8b) Top 3 review weekdays
    print("\n8b. Top 3 review weekdays:")
    top3_review_weekdays = (
        df.groupby("Review weekday")
          .size()
          .sort_values(ascending=False)
          .head(3)
          .reset_index(name="review_count")
    )
    print(top3_review_weekdays.to_string(index=False))

    # 8c) Most frequent traveler type
    print("\n8c. Most frequent traveler type:")
    print(_safe_mode(df["Traveler type"]))

    # 8d) Most frequent period of stay
    print("\n8d. Most frequent period of stay:")
    print(_safe_mode(df["Period of stay"]))


# Subsection: Visual Data Storytelling
def visual_data_storytelling() -> None:
    print("\n" + "-" * 70)
    print("Visual Data Storytelling")
    print("-" * 70)
    print("The following plots were created in the notebooks and saved in the 'plots' folder.\n")

    print("\n1. Distribution of Review Scores")
    print("   File: score_distribution.png")
    print("   Shows how review scores are distributed across all hotels."
          "\nInterpretation: The histogram shows that review Scores are "
          "\nstrongly skewed toward higher values. Most reviews cluster at 4 and 5,"
          "\nindicating generally high customer satisfaction, while low scores (1–2) are relatively rare."
          "\nThis suggests that the majority of guests rate their hotel experiences positively.")

    print("\n2. Review Score by Traveler Type")
    print("   File: score_by_traveler_type.png")
    print("   Compares score distributions for different traveler types."
          "\nInterpretation: The boxplot shows that all traveler types "
          "\ngenerally give high scores, with medians around 4 to 5. Couples and Friends tend " 
          "\nto rate hotels slightly higher and more consistently, while Families and Business travelers " 
          "\nshow greater variability and more low-score outliers. Overall, differences exist, but satisfaction is high across all traveler types.")

    print("\n3. Number of Rooms by Hotel Star Rating")
    print("   File: rooms_by_hotel_stars.png")
    print("   Illustrates hotel size (rooms) vs. star rating."
          "   \nInterpretation: The boxplot indicates that higher-star hotels " 
          "   \ngenerally have more rooms. 5-star hotels show the highest median number " 
          "   \nof rooms and a relatively wide spread, suggesting large-scale properties. " 
          "   \n4-star hotels have a lower median and less variability, while 3-star hotels "
          "   \ndisplay the greatest variation, ranging from small to very large hotels.")

    plots_dir = Path("plots")
    print(f"All plots are saved in: {plots_dir.resolve() if plots_dir.exists() else 'plots/'}")


# Subsection: Relationship Exploration
def relationship_exploration(df: pd.DataFrame) -> None:
    print("\n" + "-" * 70)
    print("Relationship Exploration")
    print("-" * 70)

    plots_dir = Path("plots")

    # 12) Plot 
    print("\n1. Member years vs helpful votes")
    print("   File: member_years_vs_helpful_votes.png")
    print("   Examines whether longer-standing members tend to receive more helpful votes.")
    print("   Interpretation: The scatter plot indicates no clear relationship between"
          "   \nMember years and Helpful votes. While some long-term members receive many votes,"
          "   \nmany do not, and some newer members also receive high vote counts. The presence"
          "   \nof a few outliers indicates that exceptional reviews can still gain visibility regardless of membership.")
    print(f"   Saved in: {plots_dir.resolve() if plots_dir.exists() else 'plots/'}")

    # 13) Casino vs score 
    print("\n2. Comparison of average Score for hotels with and without casinos.")
    casino_num = _to_num01(df["Casino"])

    casino_scores = (
        df.assign(Casino01=casino_num)
          .groupby("Casino01")["Score"]
          .mean()
          .rename({1.0: "Casino = YES", 0.0: "Casino = NO"})
    )
    print(casino_scores.to_string())

    if "Casino = NO" in casino_scores.index and "Casino = YES" in casino_scores.index:
        print(
            "\nInterpretation: The average review score for hotels without a casino "
            f"({casino_scores['Casino = NO']:.2f}) is slightly higher than for hotels with a casino "
            f"({casino_scores['Casino = YES']:.2f})."
        )

    # 14) Caesars Palace by traveler type 
    print('\n3. Traveler types and whether they rate the hotel "Caesars Palace" differently.')
    df_caesars = df[df["Hotel name"] == "Caesars Palace"].copy()
    avg_scores_by_traveler = (
        df_caesars.groupby("Traveler type")["Score"]
                  .mean()
                  .sort_values(ascending=False)
    )
    print(avg_scores_by_traveler.to_string())

    print(
        "\nInterpretation: Average scores differ by traveler type for Caesars Palace, "
        "suggesting traveler context may influence satisfaction."
    )

    # 15) Plots
    print("\n4. Correlation heatmap of numeric variables")
    print("   File: correlation_heatmap_numeric_variables.png")
    print("   Summarizes linear relationships among numeric variables.")
    print("   Interpretation: The heatmap shows strong positive correlations"
          "\nbetween Nr. reviews, Nr. hotel reviews, and Helpful votes, indicating "
          "that highly active reviewers tend to write more "
          "\nreviews and receive more helpful votes."
          " Score exhibits only weak correlations with most variables, "
          "\nsuggesting that hotel ratings are "
          "largely independent of review volume and user activity. "
          "\nAmenities such as Spa, Casino, and Hotel "
          "stars are moderately correlated, and Nr. rooms is "
          "\npositively related to several amenities, implying "
          "that larger, higher-star hotels tend to offer more "
          "\nfacilities. Finally, Member years shows almost "
          "no correlation with other variables, indicating that "
          "\nreviewer experience does not significantly influence ratings or engagement.")
    print(f"   Saved in: {plots_dir.resolve() if plots_dir.exists() else 'plots/'}")


#wrap
def section_2_analytics(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("SECTION 2 - ANALYTICS")
    print("=" * 70)

    hotel_performance_insights(df)
    visual_data_storytelling()
    relationship_exploration(df)

    print("\n" + "-" * 70)
    print("Section Summary")
    print("-" * 70)
    print(
        "This section provided descriptive insights into hotel performance and review behavior. "
        "\nIt ranked hotels by average score, examined high-review hotels and reviewer origin, "
        "\nsummarized continent-level differences, analyzed internet availability patterns, "
        "\nand explored relationships between key variables and review scores."
    )
    print()


# Section 3  Hotel Score Prediction
def _make_variable_importance_plot_from_coeffs(coef_df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    coef_df = coef_df.copy()
    coef_df["abs_coeff"] = coef_df["Coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coeff", ascending=True)

    plt.figure()
    plt.barh(coef_df["Feature"], coef_df["Coefficient"])
    plt.title("Variable Importance (Linear Regression Coefficients)")
    plt.xlabel("Coefficient")
    plt.ylabel("Feature")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def section_3_hotel_score_prediction(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("SECTION 3 - HOTEL SCORE PREDICTION")
    print("=" * 70)

    target = "Score"

    numeric_features = ["Hotel stars", "Helpful votes", "Member years", "Nr. rooms"]
    binary_features = ["Pool", "Gym", "Spa", "Casino", "Free internet", "Tennis court"]
    features = numeric_features + binary_features

    model_df = df[features + [target]].copy().dropna()
    X = model_df[features]
    y = model_df[target]

    print("\n" + "-" * 70)
    print("Model Performance")
    print("-" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("bin", "passthrough", binary_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocess),
            ("regressor", LinearRegression()),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    split_table = pd.DataFrame(
        [
            {"Set": "Train", "X shape": str(X_train.shape), "y shape": str(y_train.shape)},
            {"Set": "Test", "X shape": str(X_test.shape), "y shape": str(y_test.shape)},
        ]
    )
    print("Train/Test split sizes:")
    print(split_table.to_string(index=False))
    print("\nThe dataset is split into training (80%) and test (20%) sets to evaluate model performance on unseen data.")

    metrics_table = pd.DataFrame(
        [
            {"Metric": "R-squared (R²)", "Value": round(float(r2), 4)},
            {"Metric": "Mean Squared Error (MSE)", "Value": round(float(mse), 4)},
        ]
    )
    print("\nTest-set performance metrics:")
    print(metrics_table.to_string(index=False))

    print("\n" + "-" * 70)
    print("Variable Importance (Coefficients)")
    print("-" * 70)

    reg = model.named_steps["regressor"]
    coefs = reg.coef_

    coef_df = (
        pd.DataFrame({"Feature": features, "Coefficient": coefs})
          .sort_values("Coefficient", ascending=False)
          .reset_index(drop=True)
    )
    print(coef_df.to_string(index=False))
    print("The features that most strongly increase the predicted score are free internet, pool, and hotel start. " 
          "\nThe features that most strongly decrease it are casino and member years.")
    print(
        "\nModel interpretation: The fitted model achieves a low R-squared (around 0.05), indicating that the included "
        "\npredictors explain only a small portion of the variance in review Scores. This suggests that hotel ratings "
        "\nare likely influenced strongly by qualitative factors not captured by the selected numeric and binary features in the model. "
        "\nCoefficient signs indicate whether each feature increases or decreases the predicted Score when other variables "
        "are held constant."
    )

    var_imp_path = PLOTS_DIR / "variable_importance_coefficients.png"
    _make_variable_importance_plot_from_coeffs(coef_df, var_imp_path)
    print(f"\nVariable importance plot saved as: {var_imp_path.resolve()}")

    print("\n" + "-" * 70)
    print("Scatter Plot: Actual vs. Predicted Score")
    print("-" * 70)

    scatter_path = PLOTS_DIR / "actual_vs_predicted_scores.png"
    if scatter_path.exists():
        print(
            "The scatter plot comparing actual and predicted Scores is saved in the plots folder."
            "\nInterpretation: The plot shows that predicted Scores roughly follow the general " 
            "\nlevel of actual Scores but are widely scattered around the diagonal line. This indicates "
            "\nthat the model captures overall trends but has low precision at the individual review level, " 
            "\ntending to underpredict very high Scores and overpredict low Scores. Overall, the predictive power of the linear regression model is limited."
            f"- File: {scatter_path.name}\n"
            f"- Location: {scatter_path.resolve()}"
        )
    else:
        print(
            "Note: The file 'actual_vs_predicted_scores.png' was not found in the plots folder.\n"
            "If you already generated it in your notebook, ensure it is saved into the 'plots/' directory."
        )

    print("\n" + "-" * 70)
    print("Section Summary")
    print("-" * 70)
    print(
        "This section shows a linear regression model to predict hotel review Scores using selected numeric and "
        "\nbinary hotel/reviewer features. The reported test-set metrics show that the model has limited predictive power, "
        "\nindicating that additional qualitative factors likely drive ratings. The coefficient analysis and the saved plots "
        "\nsupport interpretation of which variables contribute most to the model’s predictions."
    )
    print()

# Section 4  Help

def section_4_help() -> None:
    print("\n" + "=" * 70)
    print("SECTION 4 - HELP")
    print("=" * 70)

    print(
        "Use the main menu by typing a number from 1 to 5 and pressing Enter. "
        "Option 1 shows the program goal, dataset context, and what analyses are included. "
        "Option 2 shows the analytics section, including hotel performance insights, visual data storytelling, "
        "and relationship exploration. "
        "Option 3 shows the hotel score prediction section and displays model performance, coefficients, and plot locations. "
        "Plots are saved in the 'plots' folder ("
        f"{PLOTS_DIR.resolve() if PLOTS_DIR.exists() else 'plots/'}). "
        "To exit the program, select option 5."
    )
    print()


# Section 5  Exit
def section_5_exit() -> None:
    print("\n" + "=" * 70)
    print("SECTION 5 - EXIT")
    print("=" * 70)
    print("Exiting program cleanly. Goodbye.")
    sys.exit(0)

# the menu itself
def _print_main_menu() -> None:
    print("\n" + "-" * 70)
    print("HOTEL ANALYTICS - MAIN MENU")
    print("-" * 70)
    print("1) Program Info")
    print("2) Analytics")
    print("3) Hotel Score Prediction")
    print("4) Help")
    print("5) Exit")


def _get_menu_choice() -> int | None:
    raw = input("Select an option (1-5): ")

    if raw.strip() == "":
        return None

    try:
        choice = int(raw)
    except ValueError:
        print("Invalid input. Please enter an integer between 1 and 5.")
        return None

    if choice < 0:
        print("Error: input must be between 1 and 5.")
        return None

    if choice >= 6:
        print("Invalid number. Please enter a number between 1 and 5.")
        return None

    return choice


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        df_raw = load_data(LoadConfig(path=DATA_PATH))
    except FileNotFoundError:
        print(f"ERROR: Dataset not found at: {DATA_PATH}")
        return
    except Exception as e:
        print(f"ERROR: Failed to load dataset. Details: {type(e).__name__}: {e}")
        return

    try:
        df = clean_data(df_raw)
    except Exception as e:
        print(f"ERROR: Failed to clean dataset. Details: {type(e).__name__}: {e}")
        return

    while True:
        _print_main_menu()
        choice = _get_menu_choice()
        if choice is None:
            continue

        match choice:
            case 1:
                section_1_program_info()
            case 2:
                section_2_analytics(df)
            case 3:
                section_3_hotel_score_prediction(df)
            case 4:
                section_4_help()
            case 5:
                section_5_exit()
            case _:
                print("Invalid input. Please enter a number between 1 and 5.")


if __name__ == "__main__":
    main()