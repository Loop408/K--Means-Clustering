import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
import plotly.express as px


@st.cache_data

def load_data() -> pd.DataFrame:
    """Load the customers dataset from a CSV file."""
    return pd.read_csv("Mall_Customers.csv")


def plot_elbow(data: pd.DataFrame, features: list[int | str]) -> None:
    """Render an elbow plot for a range of k values."""
    inertias = []
    k_values = list(range(1, 11))
    X = data[features].values
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X)
        inertias.append(km.inertia_)

    fig = px.line(x=k_values, y=inertias,
                  labels={"x": "Number of clusters", "y": "Inertia"},
                  title="Elbow Method for optimal k")
    st.plotly_chart(fig)


def main() -> None:
    st.title("🛍️ Mall Customer Segmentation with K‑Means Clustering")

    # brief intro
    st.write("Use the sidebar to pick features and number of clusters, then view the results below.")

    # load data
    df = load_data()

    st.sidebar.header("Settings")

    numeric_cols = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
    ]

    selected = st.sidebar.multiselect(
        "Features for clustering",
        options=numeric_cols,
        default=["Annual Income (k$)", "Spending Score (1-100)"],
        help="Pick at least two features to create a 2‑D scatter plot",
    )
    n_clusters = st.sidebar.slider(
        "Number of clusters",
        1,
        10,
        3,
        help="Higher values create more distinct customer groups (max 10).",
    )

    if st.sidebar.checkbox("Show raw data"):
        st.subheader("Dataset preview")
        st.dataframe(df)

    if len(selected) >= 2:
        # run clustering
        X = df[selected]
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df["Cluster"] = kmeans.fit_predict(X)

        st.subheader("Clustered scatter plot")
        st.write("Scatter plot of customers colored by cluster.")
        fig = px.scatter(
            df,
            x=selected[0],
            y=selected[1],
            color="Cluster",
            hover_data=selected,
            title=f"K={n_clusters} clusters using {selected[0]} and {selected[1]}",
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Elbow plot"):
            plot_elbow(df, selected)

        st.download_button(
            "Download CSV",
            df.to_csv(index=False),
            file_name="clustered_customers.csv",
            mime="text/csv",
        )
    else:
        st.warning(
            "Please select at least two features from the sidebar to run clustering."
        )


if __name__ == "__main__":
    main()
