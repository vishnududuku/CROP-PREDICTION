import matplotlib.pyplot as plt
import seaborn as sns

def eda(df):
    """Basic EDA with plots."""
    print(df.info())
    print(df['label'].value_counts())

    # Histograms
    for col in df.columns[:-1]:
        plt.figure(figsize=(6,4))
        plt.hist(df[col], bins=30)
        plt.title(f"Distribution of {col}")
        plt.show()

    # Correlation Heatmap (fix)
    numeric_df = df.drop("label", axis=1)
    plt.figure(figsize=(10,6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.show()

