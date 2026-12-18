from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(31)
n = 270
age = rng.integers(19,67,n)
income = rng.integers(22000,125000,n)
visits = rng.integers(1,18,n)
basket = np.round(rng.uniform(20,340,n),2)
discount = rng.choice(["Low","Medium","High"],n)
online = rng.uniform(.05,.95,n).round(2)
score = .0009*income + 2.5*visits + .18*basket + 22*online + rng.normal(0,17,n)
a,b = np.quantile(score,[1/3,2/3])
label = np.where(score<a,"Low",np.where(score<b,"Medium","High"))
df = pd.DataFrame(dict(Age=age,Annual_Income=income,Visits_Per_Month=visits,Average_Basket_Value=basket,Discount_Usage=discount,Online_Share=online,Spending_Category=label))
df.loc[[5,26,77],"Average_Basket_Value"] = np.nan
df.loc[[14,99],"Discount_Usage"] = np.nan
df = pd.concat([df,df.iloc[[3]]],ignore_index=True)
df.to_csv(OUT/"customer_data_raw.csv",index=False)
df = df.drop_duplicates().copy()
df["Average_Basket_Value"] = df["Average_Basket_Value"].fillna(df["Average_Basket_Value"].median())
df["Discount_Usage"] = df["Discount_Usage"].fillna(df["Discount_Usage"].mode()[0])
df.to_csv(OUT/"customer_data_cleaned.csv",index=False)
# Five EDA visualizations
sns.set_theme(style="whitegrid")
plt.figure(figsize=(7,4));sns.countplot(data=df,x="Spending_Category",color="steelblue");plt.tight_layout();plt.savefig(OUT/"01_categories.png");plt.close()
plt.figure(figsize=(7,4));sns.histplot(data=df,x="Annual_Income",bins=18,color="steelblue");plt.tight_layout();plt.savefig(OUT/"02_income.png");plt.close()
plt.figure(figsize=(7,4));sns.boxplot(data=df,x="Spending_Category",y="Average_Basket_Value",color="skyblue");plt.tight_layout();plt.savefig(OUT/"03_baskets.png");plt.close()
plt.figure(figsize=(7,4));sns.scatterplot(data=df,x="Annual_Income",y="Average_Basket_Value",hue="Spending_Category");plt.tight_layout();plt.savefig(OUT/"04_relationship.png");plt.close()
plt.figure(figsize=(7,4));sns.heatmap(df.select_dtypes("number").corr(),annot=True,fmt=".2f",cmap="coolwarm");plt.tight_layout();plt.savefig(OUT/"05_correlations.png");plt.close()
features=["Age","Annual_Income","Visits_Per_Month","Average_Basket_Value","Discount_Usage","Online_Share"]
X_train,X_test,y_train,y_test=train_test_split(df[features],df["Spending_Category"],test_size=.2,random_state=42,stratify=df["Spending_Category"])
numeric=[x for x in features if x!="Discount_Usage"]
def get_pipeline(model):
    prep=ColumnTransformer([("num",Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),("cat",OneHotEncoder(handle_unknown="ignore"),["Discount_Usage"])])
    return Pipeline([("prep",prep),("model",model)])
models={"Logistic Regression":LogisticRegression(max_iter=1500),"Decision Tree":DecisionTreeClassifier(max_depth=5,min_samples_leaf=5,random_state=42)}
results=[];fitted={}
for name,model in models.items():
    pipe=get_pipeline(model);pipe.fit(X_train,y_train);y_pred=pipe.predict(X_test)
    precision,recall,f1,_=precision_recall_fscore_support(y_test,y_pred,average="macro",zero_division=0)
    results.append(dict(Model=name,Accuracy=accuracy_score(y_test,y_pred),Precision=precision,Recall=recall,F1=f1))
    fitted[name]=pipe
metrics=pd.DataFrame(results).sort_values("F1",ascending=False)
metrics.to_csv(OUT/"model_comparison.csv",index=False)
best=fitted[metrics.iloc[0]["Model"]]
labels=["Low","Medium","High"]
plt.figure(figsize=(6,4));sns.heatmap(confusion_matrix(y_test,best.predict(X_test),labels=labels),annot=True,fmt="d",xticklabels=labels,yticklabels=labels,cmap="Blues");plt.xlabel("Predicted");plt.ylabel("Actual");plt.tight_layout();plt.savefig(OUT/"06_confusion_matrix.png");plt.close()
coef=best.named_steps["model"].coef_ if hasattr(best.named_steps["model"],"coef_") else None
weight=np.mean(np.abs(coef),axis=0) if coef is not None else best.named_steps["model"].feature_importances_
pd.DataFrame({"Feature":best.named_steps["prep"].get_feature_names_out(),"Influence":weight}).sort_values("Influence",ascending=False).to_csv(OUT/"feature_importance.csv",index=False)
def predict_customer(age,annual_income,visits_per_month,average_basket_value,discount_usage,online_share):
    row=pd.DataFrame([[age,annual_income,visits_per_month,average_basket_value,discount_usage,online_share]],columns=features)
    return best.predict(row)[0]
print(metrics.to_string(index=False))
print("Example category:",predict_customer(32,65000,8,145,"Medium",.5))
print("Demonstration only: synthetic customer data and rule-derived target labels.")
