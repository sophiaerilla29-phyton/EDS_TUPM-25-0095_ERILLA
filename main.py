import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew


class BrakeThermalFadingPipeline:
    def __init__(self, input_path, cleaned_path, output_folder):
        self.input_path = input_path
        self.cleaned_path = cleaned_path
        self.output_folder = output_folder
        self.data = None

        os.makedirs(self.output_folder, exist_ok=True)

    def load_data(self):
        try:
            self.data = pd.read_csv(self.input_path)

            print("Dataset loaded successfully.")
            print(f"Rows: {self.data.shape[0]}")
            print(f"Columns: {self.data.shape[1]}")

        except FileNotFoundError:
            print("dataset_original.csv not found.")

        except Exception as e:
            print(f"Error loading dataset: {e}")

    def clean_data(self):
        try:
            print("\nCleaning dataset...")

            self.data = self.data.drop_duplicates()

            for column in self.data.columns:

                if self.data[column].dtype == "object":
                    self.data[column] = self.data[column].fillna("Unknown")

                else:
                    self.data[column] = self.data[column].fillna(
                        self.data[column].median()
                    )

            self.data.to_csv(self.cleaned_path, index=False)

            print("Dataset cleaned successfully.")

        except Exception as e:
            print(f"Cleaning error: {e}")

    def show_columns(self):
        print("\nAvailable Columns:")

        for col in self.data.columns:
            print(col)

    def apply_unique_filter(self):
        try:
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_columns) < 2:
                print("Not enough numerical columns.")
                return

            temp_col = numeric_columns[0]
            speed_col = numeric_columns[1]

            average_temp = self.data[temp_col].mean()

            self.data = self.data[
                (self.data[temp_col] > average_temp)
                &
                (self.data[speed_col] >= self.data[speed_col].median())
            ]

            print("\nUnique filter applied.")
            print(f"Rows after filter: {len(self.data)}")

        except Exception as e:
            print(f"Filter error: {e}")

    def descriptive_statistics(self):
        try:
            print("\nDescriptive Statistics")

            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

            for col in numeric_columns:

                values = self.data[col].dropna().to_numpy()

                print(f"\nColumn: {col}")

                print(f"Mean: {np.mean(values):.2f}")
                print(f"Median: {np.median(values):.2f}")
                print(f"Standard Deviation: {np.std(values):.2f}")
                print(f"Variance: {np.var(values):.2f}")
                print(f"Skewness: {skew(values):.2f}")

        except Exception as e:
            print(f"Statistics error: {e}")

    def correlation_analysis(self):
        try:
            print("\nCorrelation Analysis")

            numeric_data = self.data.select_dtypes(include=[np.number])

            correlation = numeric_data.corr()

            print(correlation)

            plt.figure(figsize=(10, 6))

            sns.heatmap(correlation)

            plt.title("Correlation Heatmap")

            plt.tight_layout()

            plt.savefig(f"{self.output_folder}/correlation_heatmap.png")

            plt.close()

            print("Correlation heatmap saved.")

        except Exception as e:
            print(f"Correlation error: {e}")

    def comparative_analysis(self):
        try:
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_columns) < 2:
                print("Not enough numerical columns.")
                return

            temp_col = numeric_columns[0]
            performance_col = numeric_columns[1]

            self.data["Thermal_Group"] = np.where(
                self.data[temp_col] > self.data[temp_col].mean(),
                "High Temperature",
                "Low Temperature"
            )

            comparison = self.data.groupby("Thermal_Group")[performance_col].mean()

            print("\nComparative Analysis")

            print(comparison)

        except Exception as e:
            print(f"Comparative analysis error: {e}")

    def create_static_graphs(self):
        try:
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_columns) < 2:
                print("Not enough numerical columns.")
                return

            temp_col = numeric_columns[0]
            performance_col = numeric_columns[1]

            # Histogram
            plt.figure(figsize=(8, 5))

            plt.hist(self.data[temp_col], bins=20)

            plt.title("Brake Temperature Distribution")

            plt.xlabel(temp_col)
            plt.ylabel("Frequency")

            plt.tight_layout()

            plt.savefig(f"{self.output_folder}/histogram_temperature.png")

            plt.close()

            # Scatter Plot
            plt.figure(figsize=(8, 5))

            plt.scatter(self.data[temp_col], self.data[performance_col])

            plt.title("Brake Temperature vs Performance")

            plt.xlabel(temp_col)
            plt.ylabel(performance_col)

            plt.tight_layout()

            plt.savefig(f"{self.output_folder}/scatter_temp_distance.png")

            plt.close()

            # Boxplot
            plt.figure(figsize=(8, 5))

            sns.boxplot(
                x="Thermal_Group",
                y=performance_col,
                data=self.data
            )

            plt.title("Thermal Group Comparison")

            plt.tight_layout()

            plt.savefig(f"{self.output_folder}/boxplot_groups.png")

            plt.close()

            print("Static graphs saved.")

        except Exception as e:
            print(f"Static graph error: {e}")

    def create_animation(self):
        try:
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

            if len(numeric_columns) < 2:
                print("Not enough numerical columns.")
                return

            x_col = numeric_columns[1]
            y_col = numeric_columns[0]

            animation_data = self.data[[x_col, y_col]].dropna().head(20)

            x = animation_data[x_col].tolist()
            y = animation_data[y_col].tolist()

            plt.figure(figsize=(8, 5))

            for i in range(len(x)):

                plt.clf()

                plt.plot(
                    x[:i + 1],
                    y[:i + 1],
                    marker='o'
                )

                plt.title("Brake Temperature Animation")

                plt.xlabel(x_col)
                plt.ylabel(y_col)

                plt.pause(0.1)

            plt.savefig(f"{self.output_folder}/final_animation_frame.png")

            plt.close()

            print("Simple animation completed.")

        except Exception as e:
            print(f"Animation error: {e}")

    def run_pipeline(self):

        self.load_data()

        if self.data is not None:

            self.show_columns()

            self.clean_data()

            self.apply_unique_filter()

            self.descriptive_statistics()

            self.correlation_analysis()

            self.comparative_analysis()

            self.create_static_graphs()

            self.create_animation()


if __name__ == "__main__":

    pipeline = BrakeThermalFadingPipeline(
        input_path="data/dataset_original.csv",
        cleaned_path="data/dataset_cleaned.csv",
        output_folder="outputs"
    )

    pipeline.run_pipeline()