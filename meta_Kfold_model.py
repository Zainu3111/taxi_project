import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import Ridge
import joblib
import numpy as np
from xgboost import XGBRegressor

def evaluate_model(Mmodel, BModels):
  M_input_train = []
  M_input_val = []
  for model in BModels:
    M_input_train.append(model.predict(train_inputs))
    M_input_val.append(model.predict(val_inputes))
  train_array = np.column_stack(M_input_train)
  val_array   = np.column_stack(M_input_val)
  train = pd.DataFrame(train_array)
  val = pd.DataFrame(val_array)
  Mmodel.fit(train_array, train_targets)
  train_preds = Mmodel.predict(train)
  val_preds = Mmodel.predict(val)
  train_rmse = root_mean_squared_error(train_preds, train_targets)
  val_rmse = root_mean_squared_error(val_preds, val_targets)
  return train_rmse, val_rmse
def predict_and_submit(Mmodel, Bmodel,  test_inputs, fname):
  M_input_train = []
  
  for model in Bmodel:
    M_input_train.append(model.predict(test_inputs))
    
  test_array = np.column_stack(M_input_train)
  
  test = pd.DataFrame(test_array)
  
  test_preds = Mmodel.predict(test)
   
  sub_df = pd.read_csv('./data/sample_submission.csv')
  sub_df['fare_amount'] = test_preds
  sub_df.to_csv(fname, index=None)
  return sub_df

train_inputs = pd.read_parquet('train_inputs.parquet')
test_inputs = pd.read_parquet('test_inputs.parquet')
val_inputes = pd.read_parquet('val_inputs.parquet')
train_targets = pd.read_parquet('train_targets.parquet')
val_targets = pd.read_parquet('val_targets.parquet')

lgbm = joblib.load('Base_Kfold_LGBM.joblib')
xgb = joblib.load('Base_Kfold_XGB.joblib')  1``

inp = lgbm


meta_model = Ridge()

print(evaluate_model(meta_model, inp))

predict_and_submit(meta_model, inp, test_inputs, 'stack_Kfold_submission_2.csv')