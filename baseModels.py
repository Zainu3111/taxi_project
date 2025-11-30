import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
def evaluate_model(model):
  train_preds = model.predict(train_inputs)
  train_rmse = root_mean_squared_error(train_preds, train_targets)
  val_preds = model.predict(val_inputes)
  val_rmse = root_mean_squared_error(val_preds, val_targets)
  return train_rmse, val_rmse

train_inputs = pd.read_parquet('train_inputs.parquet')
test_inputs = pd.read_parquet('test_inputs.parquet')
val_inputes = pd.read_parquet('val_inputs.parquet')
train_targets = pd.read_parquet('train_targets.parquet')
val_targets = pd.read_parquet('val_targets.parquet')

 

kf = KFold(n_splits=5, shuffle=True, random_state=31)


models = []
for train_ind, val_ind in kf.split(train_inputs):
  x_train, train_tar = train_inputs.iloc[train_ind], train_targets.iloc[train_ind]
  x_val, val_tar = train_inputs.iloc[val_ind], train_targets.iloc[val_ind]
  model = XGBRegressor(random_state=31, n_jobs=-1, max_depth=4, n_estimators=95).fit(x_train, train_tar)
  models.append(model)
  print(evaluate_model(model))  

joblib.dump(models, 'Base_Kfold_XGB.joblib')
