import matplotlib
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import GridSearchCV

train_inputs = pd.read_parquet('train_inputs.parquet')
test_inputs = pd.read_parquet('test_inputs.parquet')
val_inputes = pd.read_parquet('val_inputs.parquet')
train_targets = pd.read_parquet('train_targets.parquet')
val_targets = pd.read_parquet('val_targets.parquet')

def evaluate_model(model):
  train_preds = model.predict(train_inputs)
  train_rmse = root_mean_squared_error(train_preds, train_targets)
  val_preds = model.predict(val_inputes)
  val_rmse = root_mean_squared_error(val_preds, val_targets)
  return train_rmse, val_rmse

def predict_and_submit(model, test_inputs, fname):
  test_preds = model.predict(test_inputs)
  sub_df = pd.read_csv('./data/sample_submission.csv')
  sub_df['fare_amount'] = test_preds
  sub_df.to_csv(fname, index=None)
  return sub_df

#model1 = Ridge(random_state=31)
#model2 = RandomForestRegressor(random_state=31, n_jobs=-1, max_depth=10, n_estimators=95, min_samples_split=5)
#model3 = 
model4 = LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=80, max_depth=10)

param_grid = [{'n_estimators':[200,250,400], 'num_leaves':[25,50,128], 'max_depth':[3, 10, 15]}]

grid = GridSearchCV(model4, param_grid, cv=5, scoring='neg_root_mean_squared_error', return_train_score=True)
grid.fit(train_inputs, train_targets)
print(grid)