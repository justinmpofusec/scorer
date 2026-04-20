import argparse
import pandas as pd
from joblib import load
from uba.feature_extractor import get_model_feature_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model")
    parser.add_argument("--input-csv", required=True, help="Input abnormal windows CSV")
    parser.add_argument("--output-csv", default="data/scored_windows.csv", help="Output scored CSV")
    args = parser.parse_args()

    # Load model and data
    model = load(args.model)
    df = pd.read_csv(args.input_csv)

    # Features used by the model
    feature_cols = get_model_feature_columns()
    X = df[feature_cols]

    # Score with model
    predictions = model.predict(X)
    anomaly_scores = model.decision_function(X)

    # Build a brand new output dataframe
    result_df = pd.DataFrame({
        "username": df["username"],
        "window_id": df["window_id"],
        "start_time": df["start_time"],
        "end_time": df["end_time"],
        "prediction": predictions,
        "anomaly_score": anomaly_scores,
        "failed_logins": df["failed_logins"],
        "successful_logins": df["successful_logins"],
        "sudo_count": df["sudo_count"],
        "invalid_user_attempts": df["invalid_user_attempts"],
        "external_ip_count": df["external_ip_count"],
        "off_hours_events": df["off_hours_events"],
        "duration_seconds": df["duration_seconds"]
    })

    # Save results
    result_df.to_csv(args.output_csv, index=False)

    print("\nScoring complete.\n")
    print(result_df)
    print(f"\nSaved to: {args.output_csv}")


if __name__ == "__main__":
    main()
