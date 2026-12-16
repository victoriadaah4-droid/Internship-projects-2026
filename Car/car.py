import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#======================================================================================

#Load data
df=pd.read_csv("car data.csv")
TARGET="Selling_Price"
print(df.shape)
print(df.isna().sum()[df.isna().sum()>0])

#Engineering
if"Car_Name" in df.columns:
    df["brand"]=df["Car_Name"].str.split().str[0].str.lower()
   
#Average price of the brand
df=df.drop(columns=["Car_Name"])
x= df.drop(columns=[TARGET])
y=df[TARGET]
x_train, x_test, y_train, y_test= train_test_split(
    x,y,test_size=0.2, random_state=42
)
if "brand" in x_train.columns:
    goodwill=y_train.groupby(x_train["brand"]).mean()
    for part in (x_train, x_test):
        part["brand_goodwill"]=part["brand"].map(goodwill).fillna(y_train.mean())


#preproessing
num_cols=x_train.select_dtypes(include=np.number).columns
cat_cols=x_train.select_dtypes(exclude=np.number).columns
pre=ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),("sc", StandardScaler())]), num_cols),
    ("cat",Pipeline([("imp", SimpleImputer(strategy="most_frequent")),("oh", OneHotEncoder(handle_unknown="ignore"))]),cat_cols),
]) 

#Train and Evaluate
models={
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
}
results={}
for name, model in models.items():
    pipe=Pipeline([("pre",pre), ("model",model)]).fit(x_train,y_train)
    pred=pipe.predict(x_test)
    results[name]=(pipe,pred)
    print(f"\n{name}")
    print("MAE:", round(mean_absolute_error(y_test,pred),2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, pred)), 2))
    print("R2:", round(r2_score(y_test,pred), 3))


#Plot actual vs Predicted
best=max(results, key=lambda n: r2_score(y_test, results[n][1]))
plt.scatter(y_test, results[best][1], alpha=0.7)
lims=[y_test.min(), y_test.max()]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual_price")
plt.ylabel("Predicted_price")
plt.title(f"Actual vs Predicted({best})")
plt.savefig("actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.show()

