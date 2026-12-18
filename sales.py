import pandas as pd
import numpy as np
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#Load CSV
df= pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "Advertising.csv")
df= df.loc[:, ~df.columns.str.match(r"^Unnamed")].drop_duplicates()
target= next((c for c in df.columns if c.strip().lower()=="sales"), None)
if target is None:
    sys.exit(f"No 'Sales' column found. Columns: {list(df.columns)}")
df= df.dropna(subset=[target])
x,y= df.drop(columns=target), df[target]
num=x.select_dtypes("number").columns.tolist()
cat=[c for c in x.columns if c not in num]
print(df.describe().round(2), "\n\nMissing vaalues:\n", df.isna().sum())


#Transform
prep= ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale",StandardScaler())]),num),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]),cat),
])

#Compare models
x_train, x_test, y_train, y_test= train_test_split(x,y, test_size=0.2, random_state=42)
models={
    "Linear": LinearRegression(),
    "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}
pipes= {n:Pipeline([("prep", prep), ("model", m)]) for n, m in models.items()}
cv= KFold(5, shuffle=True, random_state=42)
scores= {n: cross_val_score(p, x_train, y_train, cv=cv, scoring="r2").mean()
    for n, p in pipes.items()}
best_name= max(scores, key=scores.get)
best= pipes[best_name].fit(x_train, y_train)
pred= best.predict(x_test)
print("\nCross-validated R2:", {n: round(s, 3) for n, s in scores.items()})
print(f"Best: {best_name} |Test R2 {r2_score(y_test, pred):.3f} |"
    f"MAE {mean_absolute_error(y_test, pred):.2f} |"
    f"RMSE {mean_squared_error(y_test, pred)** 0.5:.2f}")

imp=permutation_importance(best, x_test, y_test, n_repeats=30, random_state=42)
imp= pd.Series(imp.importnance_mean, index=x.columns).sort_values(ascending=False)
print("\nFeature importance:\n", imp.round(3))

base= best.predict(x).mean()
print("\npredicted change in average sales for a 10% increase:")
effects={}
for c in num:
    x_new= x.copy()
    x_new[c]= x_new[c] *1.10
    effects[c]=best.prediction(x_new).mean()-base
    print(f" {c}:{effects[c]:+.3f}")


    print(f"\nInsights:\n- Strongest predictor:{imp.index[0]}")
    if effects:
        print(f"- Largest response to a 10% increase: {max(effects, key=effects.get)}")
    weak=imp[imp<0.01].index.tolist()
    if weak:
        print(f"-Little predictive value: {','.join(weak)}.Test for cutting budget.")
print("- These are associations, not proof of cause. Confirm with A/B tests.")


fig,ax=plt.subplots(1,2,figsize=(12,5))
ax[0].scatter(y_test,pred)
ax[0].plot([y.min(),y.max(),y.min(),y.max()],"r--")
ax[0].set(title="Actual vs predicted",xlabel="Actual",ylabel="Predicted")
imp.sort_values().plot.barh(ax=ax[1], title="Feature importance")
plt.tight_layout()
plt.savefig("sales_results.png",dpi=150)
