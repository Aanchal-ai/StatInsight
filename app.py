import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import shapiro
from statsmodels.graphics.gofplots import qqplot

st.set_page_config(
    page_title="StatInsight",
    page_icon="📊",
    layout="wide"
)

st.title("📊 StatInsight")
st.markdown("### Automated Statistical Data Analysis Toolkit")

# Sidebar
page = st.sidebar.selectbox(
    "Navigation",
    [
        "Dashboard",
        "Dataset Overview",
        "Descriptive Statistics",
        "Visualizations",
        "QQ Plot",
        "Normality Test",
        "Transformations",
        "Confidence Interval",
        "Statistical Tests",
        "Generate Report"
    ]
)

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload a CSV file to continue.")
    st.stop()

df = pd.read_csv(uploaded_file)

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

# ==========================
# Dashboard
# ==========================

if page == "Dashboard":

    st.header("Dashboard")

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Rows",df.shape[0])
    c2.metric("Columns",df.shape[1])
    c3.metric("Missing",int(df.isnull().sum().sum()))
    c4.metric("Duplicates",df.duplicated().sum())

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

# ==========================
# Dataset Overview
# ==========================

elif page=="Dataset Overview":

    st.header("Dataset Information")

    st.write("### Shape")
    st.write(df.shape)

    st.write("### Data Types")
    st.dataframe(df.dtypes.astype(str))

    st.write("### Missing Values")
    st.dataframe(df.isnull().sum())

    st.write("### Unique Values")

    unique=pd.DataFrame({
        "Column":df.columns,
        "Unique Values":[df[col].nunique() for col in df.columns]
    })

    st.dataframe(unique)

# ==========================
# Statistics
# ==========================

elif page=="Descriptive Statistics":

    st.header("Descriptive Statistics")

    column=st.selectbox(
        "Choose Numerical Column",
        numeric_cols
    )

    s=df[column]

    stats_df=pd.DataFrame({

        "Statistic":[
            "Count",
            "Mean",
            "Median",
            "Mode",
            "Variance",
            "Std Dev",
            "Min",
            "Max",
            "Skewness",
            "Kurtosis"
        ],

        "Value":[

            s.count(),
            s.mean(),
            s.median(),
            s.mode()[0],
            s.var(),
            s.std(),
            s.min(),
            s.max(),
            s.skew(),
            s.kurt()

        ]

    })

    st.dataframe(stats_df)

# ==========================
# Visualizations
# ==========================

elif page=="Visualizations":

    st.header("Visualizations")

    column=st.selectbox(
        "Select Column",
        numeric_cols
    )

    chart=st.selectbox(

        "Chart",

        [
            "Histogram",
            "Boxplot",
            "Violin Plot",
            "Distribution Plot",
            "Correlation Heatmap"
        ]
    )

    if chart=="Histogram":

        fig,ax=plt.subplots(figsize=(8,4))
        sns.histplot(df[column],kde=True,ax=ax)
        st.pyplot(fig)

    elif chart=="Boxplot":

        fig,ax=plt.subplots(figsize=(8,4))
        sns.boxplot(x=df[column],ax=ax)
        st.pyplot(fig)

    elif chart=="Violin Plot":

        fig,ax=plt.subplots(figsize=(8,4))
        sns.violinplot(x=df[column],ax=ax)
        st.pyplot(fig)

    elif chart=="Distribution Plot":

        fig,ax=plt.subplots(figsize=(8,4))
        sns.histplot(df[column],kde=True,ax=ax)
        st.pyplot(fig)

    elif chart=="Correlation Heatmap":

        fig,ax=plt.subplots(figsize=(8,6))
        sns.heatmap(
            df[numeric_cols].corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )
        st.pyplot(fig)

# ==========================
# QQ Plot
# ==========================

elif page=="QQ Plot":

    st.header("QQ Plot")

    column=st.selectbox(
        "Select Column",
        numeric_cols
    )

    fig=plt.figure(figsize=(6,6))
    qqplot(df[column],line="s")
    st.pyplot(fig)

# ==========================
# NORMALITY TEST
# ==========================

elif page=="Normality Test":

    st.header("Normality Test")

    results=[]

    for col in numeric_cols:

        stat,p=shapiro(df[col].dropna())

        if p>0.05:
            conclusion="Normally Distributed"
        else:
            conclusion="Not Normally Distributed"

        results.append([
            col,
            round(stat,4),
            round(p,5),
            conclusion
        ])

    normality=pd.DataFrame(
        results,
        columns=[
            "Column",
            "Statistic",
            "P-Value",
            "Conclusion"
        ]
    )

    st.dataframe(normality)

# ==========================
# TRANSFORMATIONS
# ==========================

elif page=="Transformations":

    from scipy.stats import boxcox, yeojohnson

    st.header("Automatic Transformations")

    column=st.selectbox(
        "Select Column",
        numeric_cols
    )

    x=df[column].dropna()

    fig,axs=plt.subplots(3,2,figsize=(12,12))

    sns.histplot(x,kde=True,ax=axs[0,0])
    axs[0,0].set_title("Original")

    if (x>0).all():

        log=np.log(x)
        sns.histplot(log,kde=True,ax=axs[0,1])
        axs[0,1].set_title("Log")

        sqrt=np.sqrt(x)
        sns.histplot(sqrt,kde=True,ax=axs[1,0])
        axs[1,0].set_title("Square Root")

        reciprocal=1/x
        sns.histplot(reciprocal,kde=True,ax=axs[1,1])
        axs[1,1].set_title("Reciprocal")

        bc,_=boxcox(x)
        sns.histplot(bc,kde=True,ax=axs[2,0])
        axs[2,0].set_title("Box-Cox")

    yj,_=yeojohnson(x)
    sns.histplot(yj,kde=True,ax=axs[2,1])
    axs[2,1].set_title("Yeo-Johnson")

    plt.tight_layout()

    st.pyplot(fig)

# ==========================
# CONFIDENCE INTERVAL
# ==========================

elif page=="Confidence Interval":

    from scipy import stats

    st.header("95% Confidence Interval")

    column=st.selectbox(
        "Select Column",
        numeric_cols
    )

    x=df[column].dropna()

    mean=x.mean()

    sem=stats.sem(x)

    ci=stats.t.interval(
        0.95,
        len(x)-1,
        loc=mean,
        scale=sem
    )

    st.metric("Mean",round(mean,2))

    st.metric(
        "Lower CI",
        round(ci[0],2)
    )

    st.metric(
        "Upper CI",
        round(ci[1],2)
    )

# ==========================
# OUTLIERS
# ==========================

    st.subheader("Outlier Detection")

    Q1=x.quantile(.25)
    Q3=x.quantile(.75)

    IQR=Q3-Q1

    lower=Q1-1.5*IQR
    upper=Q3+1.5*IQR

    out=((x<lower)|(x>upper)).sum()

    st.metric("Outliers",out)

# ==========================
# STATISTICAL TESTS
# ==========================

elif page=="Statistical Tests":

    from scipy.stats import ttest_ind,f_oneway

    st.header("Statistical Tests")

    test=st.selectbox(

        "Choose Test",

        [
            "Independent T-Test",
            "ANOVA"
        ]
    )

    if test=="Independent T-Test":

        cat=st.selectbox(
            "Binary Categorical Column",
            [c for c in categorical_cols if df[c].nunique()==2]
        )

        num=st.selectbox(
            "Numeric Column",
            numeric_cols
        )

        groups=df[cat].unique()

        g1=df[df[cat]==groups[0]][num]
        g2=df[df[cat]==groups[1]][num]

        stat,p=ttest_ind(g1,g2)

        st.write("Statistic :",round(stat,4))
        st.write("P-value :",round(p,5))

        if p<0.05:

            st.success("Reject Null Hypothesis")

        else:

            st.warning("Fail to Reject Null Hypothesis")

    else:

        cat=st.selectbox(
            "Categorical Column",
            categorical_cols
        )

        num=st.selectbox(
            "Numeric Column",
            numeric_cols
        )

        groups=[]

        for value in df[cat].unique():

            groups.append(
                df[df[cat]==value][num]
            )

        stat,p=f_oneway(*groups)

        st.write("Statistic :",round(stat,4))
        st.write("P-value :",round(p,5))

        if p<0.05:

            st.success("At least one group differs.")

        else:

            st.warning("No Significant Difference.")

# ==========================
# REPORT
# ==========================

elif page=="Generate Report":

    st.header("Statistical Report")

    report=f"""
STATINSIGHT REPORT

Rows : {df.shape[0]}
Columns : {df.shape[1]}

Missing Values :
{df.isnull().sum()}

Summary Statistics

{df.describe()}

Generated Successfully.
"""

    st.download_button(
        "Download Report",
        report,
        file_name="StatInsight_Report.txt"
    )